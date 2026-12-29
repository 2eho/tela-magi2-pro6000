#!/usr/bin/env python3
"""Transitional IO bridge: upstream encoders/codecs, Tela native denoiser.

No upstream 482B transformer is instantiated. Separate processes release the
codec VRAM before the C++ sampler starts. This is a source-only draft; no
generation, build, or test has been run for this revision.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import time
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING
import subprocess
import sys
import tempfile

if TYPE_CHECKING or __package__:
    from . import sampling_steps
else:
    import sampling_steps


def load_upstream(args):
    # Validate the requested checkout rather than installing anything implicitly.
    root = Path(args.upstream).expanduser().resolve()
    if not (root / "inference" / "pipeline" / "pipeline.py").is_file():
        raise ValueError("expected the Sand.ai MAGI-2 checkout")
    sys.path.insert(0, str(root))
    os.environ["MAGI2_CKPT_ROOT"] = str(Path(args.checkpoint_root).expanduser().resolve())
    import torch
    from inference.common.magi2_config import load_config
    from inference.pipeline import pipeline
    from inference.pipeline.data_proxy import References, Sequence, tokens
    from inference.model.text_encoder import JointTextEncoder
    from inference.model.ear_vae import AudioVAE
    from inference.model.vae2_2 import get_vae2_2
    from inference.model.turbo_vaed import get_turbo_vaed
    from safetensors.torch import load_file, save_file

    device = torch.device("cuda", args.device)
    torch.cuda.set_device(device)
    config = load_config(str(Path(args.config).resolve()))

    class NativeWan:
        """Reuse Tela's Wan2.2 C++ encoder/teacher decoder with a process boundary."""
        def __init__(self):
            if not args.wan_weights:
                raise ValueError("--wan-bin requires --wan-weights")
        def invoke(self, mode, name, tensor):
            with tempfile.TemporaryDirectory(prefix="tela-magi2-wan-") as t:
                inp, out = Path(t)/"in.safetensors", Path(t)/"out.safetensors"
                save_file({name: tensor.float().cpu().contiguous()}, str(inp))
                subprocess.run([args.wan_bin, mode, args.wan_weights, str(inp), str(out),
                                str(args.device), str(args.wan_tile)], check=True)
                return load_file(str(out), device="cpu")["z" if mode == "encode" else "rgb"]
        def encode(self, video):
            if video.ndim != 5 or video.shape[0] != 1:
                raise ValueError("native Wan expects one [1,C,T,H,W] video")
            rgb = video[0].permute(1,0,2,3)
            # Upstream Wan drops incomplete groups of four trailing frames.
            rgb = rgb[:1+4*((rgb.shape[0]-1)//4)]
            return self.invoke("encode", "rgb", rgb)[None]
        def decode(self, latent):
            if latent.ndim != 5 or latent.shape[0] != 1:
                raise ValueError("native Wan expects one latent clip")
            return self.invoke("decode", "z", latent[0]).permute(1,0,2,3)[None]

    class CodecOnly(pipeline.Magi2Pipeline):
        def __init__(self, cfg, mode):
            # Do not call Magi2Pipeline.__init__: it loads the 482B transformer.
            self.config, self.ec, self.device = cfg, cfg.evaluation_config, device
            ec = self.ec
            if mode == "prepare":
                self.text_encoder = JointTextEncoder(ec.txt_model_path, device, offload=True)
                self.vae = NativeWan() if args.wan_bin else get_vae2_2(ec.vae_model_path, device, weight_dtype=torch.float32)
            elif args.wan_bin:
                self.vae = NativeWan()
            elif ec.video_decoder == "turbo":
                self.turbo_vae = get_turbo_vaed(ec.turbo_vae_model_path, device, torch.bfloat16)
            else:
                self.vae = get_vae2_2(ec.vae_model_path, device, weight_dtype=torch.float32)
            self.audio_vae = AudioVAE(ec.audio_vae_model_path, ec.audio_latent_stats_path, device)

        def _decode_video(self, latent, tail):
            if not args.wan_bin:
                return super()._decode_video(latent, tail)
            video = self.vae.decode(latent[None])[0]
            frames = video.float().mul(0.5).add(0.5).clamp(0,1).mul(255).permute(1,2,3,0).to(torch.uint8).cpu()
            return torch.cat([frames] + [frames[-1:]] * tail).numpy()


    return torch, pipeline, References, Sequence, tokens, CodecOnly, config, device, load_file, save_file


def fresh(path):
    p = Path(path)
    if p.exists():
        raise FileExistsError(f"not overwriting {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def prepare(args):
    tensors_path = fresh(args.tensors)
    manifest_path = fresh(args.manifest)
    torch, pipe, References, Sequence, tokens, CodecOnly, cfg, device, _, save_file = load_upstream(args)
    ec = cfg.evaluation_config
    refs = json.loads(Path(args.references).read_text()) if args.references else []
    if not isinstance(refs, list):
        raise ValueError("references JSON must contain the upstream list of slots")
    req = pipe.Request(
        prompt=args.prompt, image=args.first_frame, reference_groups=refs,
        seconds=args.seconds, resolution=args.resolution, aspect_ratio=args.aspect,
        fps=args.fps, seed=args.seed, enhance_prompt=False,
    )
    if req.resolution not in pipe.SIZES or req.aspect_ratio not in pipe.ASPECT_RATIOS or req.fps not in pipe.FRAME_RATES:
        raise ValueError("invalid official resolution, aspect ratio or fps")
    if not 0 < req.seconds <= 30:
        raise ValueError("duration must be positive and no more than 30 seconds")

    with torch.no_grad():
        width, height = pipe.SIZES[req.resolution][req.aspect_ratio]
        if args.width is not None or args.height is not None:
            if args.width is None or args.height is None or min(args.width,args.height)<16 or args.width%16 or args.height%16:
                raise ValueError("custom width and height must both be positive multiples of 16")
            width,height=args.width,args.height
        T, A = pipe.latent_lengths(req.seconds, req.fps, ec.vae_stride[0])
        grid = (T, height // ec.vae_stride[1], width // ec.vae_stride[2])
        model = CodecOnly(cfg, "prepare")
        cond = model._encode_conditions(req, width, height)
        # Re-use the upstream sequence builder on the host, avoiding extra VRAM.
        seq = Sequence(
            ec.data_proxy_config, grid=grid, fps=req.fps, stride=ec.vae_stride[0],
            audio_len=A, text=cond["text"].cpu(),
            refs=References(audios=cond["ref_audios"], images=cond["ref_images"],
                           videos=cond["ref_videos"], audio_parents=cond["audio_parents"]),
            device=torch.device("cpu"),
        )
        video = pipe.sample_noise((1, ec.z_dim, *grid), seed=req.seed, stream="base_video", device="cpu")[0]
        audio = pipe.sample_noise((1, A, 64), seed=req.seed, stream="base_audio", device="cpu")[0]
        locked = 0
        if cond["first_frame"] is not None:
            frame = cond["first_frame"].to(dtype=video.dtype, device="cpu")
            if tuple(frame.shape) != (ec.z_dim, 1, grid[1], grid[2]):
                raise ValueError("first-frame latent incompatible with requested grid")
            video[:, :1] = frame
            locked = grid[1] * grid[2]
        x = seq.static_x.clone()
        x[:seq.V, :video.shape[0]] = tokens(video).float()
        x[seq.V:seq.V + seq.A, :audio.shape[1]] = audio.float()
        save_file({
            "x": x.float().cpu().contiguous(),
            "text": seq.text.float().cpu().contiguous(),
            "coords": seq.coords.float().cpu().contiguous(),
            "modality": seq.modality.to(dtype=torch.uint8, device="cpu").contiguous(),
        }, str(tensors_path))
        manifest = dict(video_rows=seq.V, audio_rows=seq.A, locked_video_rows=locked, valid_rows=seq.valid,
                        grid=list(grid), fps=req.fps, channels=ec.z_dim, rows=seq.total,
                        resolution=req.resolution, aspect=req.aspect_ratio, width=width, height=height, seed=req.seed)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Prepared latent sequence; no MAGI-2 transformer loaded.")


def decode(args):
    output = fresh(args.output)
    torch, pipe, _, _, _, CodecOnly, cfg, device, load_file, _ = load_upstream(args)
    m = json.loads(Path(args.manifest).read_text())
    grid = tuple(int(v) for v in m["grid"])
    if len(grid) != 3 or min(grid) < 1:
        raise ValueError("invalid latent grid")
    V, A, C, fps = int(m["video_rows"]), int(m["audio_rows"]), int(m["channels"]), float(m["fps"])
    if V != grid[0] * grid[1] * grid[2] or A < 1 or C != cfg.evaluation_config.z_dim:
        raise ValueError("invalid manifest")
    x = load_file(args.latents, device="cpu")["latents"]
    if tuple(x.shape) != (int(m["rows"]), 64) or V+A > x.shape[0]:
        raise ValueError("sample result incompatible with manifest")
    with torch.no_grad():
        model = CodecOnly(cfg, "decode")
        video = x[:V, :C].T.contiguous().reshape(C, *grid).to(device)
        audio = x[V:V+A, :64].contiguous().to(device)
        frames = model._decode_video(video, pipe.tail_frames(fps))
        wave = model._decode_audio(audio)
        pipe.save_video(str(output), frames, fps, wave, model.audio_vae.sample_rate)
    print(f"Saved {output}")


def checkpoint_identity(path):
    """Identify the actual index and all local shards without hashing 272 GB."""
    index = Path(path).expanduser().resolve()
    data = json.loads(index.read_text())
    mapping = data.get("weight_map")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError("checkpoint index has no weight_map")
    shards = []
    for name in sorted(set(mapping.values())):
        relative=Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid shard name: {name}")
        shard = (index.parent / relative).resolve()
        if not shard.is_file():
            raise FileNotFoundError(f"missing or invalid shard: {name}")
        stat = shard.stat()
        shards.append([name, stat.st_size, stat.st_mtime_ns])
    return {"path": str(index), "index_sha256": hashlib.sha256(index.read_bytes()).hexdigest(),
            "bytes": sum(s[1] for s in shards), "shards": shards}


def fingerprint_file(path):
    p = Path(path).expanduser().resolve()
    st = p.stat()
    return {"path": str(p), "bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def run(args):
    # Save immutable job parameters and stage markers. If decoding or sampling
    # is interrupted, --resume reuses only completed artifacts from this job.
    work = Path(args.workdir).expanduser().resolve()
    output = Path(args.output).expanduser().resolve()
    output = fresh(output)
    if args.profile == "pro6000":
        args.native_fp4 = args.dense_fp4 = args.prefetch = True
        if args.cache_gib == 0: args.cache_gib = 32
        if args.expert_group == 1: args.expert_group = 16
        if args.expert_chunk == 1024 and not args.layer_cache and not args.group_quant: args.expert_chunk = 256
    if args.expert_group not in range(1,33) or args.expert_group > 1 and not args.native_fp4:
        raise ValueError("expert group must be 1..32; groups >1 require NVFP4")
    if not 0 <= args.cache_gib <= 96 or args.cache_gib and not args.native_fp4:
        raise ValueError("cache must be 0..96 GiB and requires native NVFP4")
    if not 0 < args.row_chunk <= 8192 or not 0 < args.expert_chunk <= 8192:
        raise ValueError("chunk sizes must be 1..8192")
    if args.layer_cache and (not args.native_fp4 or args.expert_group<2 or not args.cache_gib or args.roofline):
        raise ValueError("whole-layer cache requires grouped native FP4, fixed grouping and a positive cache budget")
    if args.group_quant and (not args.fused_experts or args.expert_group<2 or args.expert_chunk%4):
        raise ValueError("group quantization requires grouped fused experts and a multiple-of-four chunk")
    if args.host_layers and (not args.layer_cache or args.host_layers<0 or not sys.platform.startswith("linux")):
        raise ValueError("host placement requires Linux, --layer-cache and a positive number of layers")
    if not 4<=args.cache_reserve_gib<=96:
        raise ValueError("cache reserve must be 4..96 GiB")
    if min(args.video_window_rows,args.video_anchor_tiles,args.full_attention_every)<0:
        raise ValueError("attention options must be nonnegative")

    if args.roofline and (not args.native_fp4 or args.expert_group<2 or not 0<args.pcie_gbps<=256 or not 0<args.fp4_tflops<=10000):
        raise ValueError("roofline requires native FP4 group >=2 and positive rate assumptions")
    if args.liteca_require_skip and (not args.liteca or args.liteca_max_skip <= 0):
        raise ValueError("require-skip needs --liteca and a positive skip limit")
    if args.liteca_hybrid and (not args.liteca or args.liteca_max_skip > 1):
        raise ValueError("hybrid LiteCa requires --liteca and at most one consecutive skip")
    if args.liteca_step_clock and not args.liteca:
        raise ValueError("LiteCa step clock requires --liteca")
    if args.liteca_phase_io and (not args.liteca or args.liteca_hybrid or args.liteca_rank != 1):
        raise ValueError("phased I/O requires --liteca --liteca-rank 1 without hybrid mode")
    if not (args.liteca_hybrid or args.liteca_phase_io) and args.liteca_audio_mix != 1:
        raise ValueError("audio mixing requires hybrid or phased LiteCa")
    if not 0 <= args.dense_cache_mib <= 4096 or (args.dense_cache_mib and not args.dense_fp4):
        raise ValueError("dense cache requires dense FP4 and 0..4096 MiB")
    if not 2 <= args.host_reserve_gib <= 65536 or (
        args.touch_dense_seconds and not 0.1 <= args.touch_dense_seconds <= 60
    ):
        raise ValueError("invalid host reserve or refresh interval")
    if (args.touch_dense_seconds or args.host_reserve_gib != 8) and not args.host_layers:
        raise ValueError("custom RAM settings require --host-layers")
    if args.liteca:
        if not (3 <= args.liteca_warmup <= 8 and 2 <= args.liteca_refresh <= 5
                and 1 <= args.liteca_rank <= 3 and 0 <= args.liteca_max_skip <= 2
                and 0 < args.liteca_video_error <= 1 and 0 < args.liteca_audio_error <= 1
                and 1 <= args.liteca_cache_gib <= 96
                and 1 <= args.liteca_tail <= 16 and 0 < args.liteca_audio_mix <= 1):
            raise ValueError("invalid MAGI-2 LiteCa settings")
        if args.video_window_rows or args.sol_attn or args.fp4_attn or args.spectral:
            print("Warning: combining unvalidated cache and attention/spectral approximations.",flush=True)
    if (args.sol_attn or args.fp4_attn) and (args.video_window_rows or (args.sol_attn and args.fp4_attn) or not 0<=args.adaptive_tau<=4 or args.adaptive_local_tiles<0
                          or args.adaptive_warmup<0 or args.adaptive_tail<1 or args.adaptive_min_rows<64):
        raise ValueError("invalid Sol-style attention settings; fixed local sparse and adaptive paths are exclusive")
    if args.spectral and (not 0.35<=args.spectral<1 or args.spectral_switch_step<1):
        raise ValueError("spectral scale must be 0.35..<1 with positive switch step")

    checkpoint = checkpoint_identity(args.index)
    args.index = checkpoint["path"]
    args.native_bin = str(Path(args.native_bin).expanduser().resolve())
    args.config = str(Path(args.config).expanduser().resolve())
    args.upstream = str(Path(args.upstream).expanduser().resolve())
    args.checkpoint_root = str(Path(args.checkpoint_root).expanduser().resolve())
    for key in ("first_frame","references","wan_bin","wan_weights"):
        value = getattr(args,key)
        if value: setattr(args,key,str(Path(value).expanduser().resolve()))
    if not os.access(args.native_bin,os.X_OK):
        raise ValueError("native sampler binary is not executable")
    # Source/config/shard identities are recorded. The codec weights themselves
    # are not hashed; do not replace checkpoint files in a resumable job.
    identity = {k:v for k,v in vars(args).items() if k not in ("fn","resume","output","workdir")}
    if args.steps is None:
        identity.pop("steps")  # Pre-override jobs used the hashed model config.
    for key in ("layer_cache", "host_layers", "group_quant", "dense_cache_mib", "touch_dense_seconds", "liteca_phase_io"):
        if not identity[key]: identity.pop(key)
    identity.pop("liteca_require_skip", None)  # Only affects when to abort a benchmark.
    for key, default in (("host_reserve_gib", 8), ("liteca_hybrid", False), ("liteca_step_clock", False), ("liteca_tail", 1), ("liteca_audio_mix", 1.0)):
        if identity[key] == default: identity.pop(key)
    identity["checkpoint"] = checkpoint
    identity["config_sha256"] = hashlib.sha256(Path(args.config).read_bytes()).hexdigest()
    identity["native_binary"] = fingerprint_file(args.native_bin)
    if args.first_frame: identity["first_frame_file"] = fingerprint_file(args.first_frame)
    if args.references:
        identity["references_sha256"] = hashlib.sha256(Path(args.references).read_bytes()).hexdigest()
        refs=json.loads(Path(args.references).read_text())
        identity["reference_files"] = [fingerprint_file(path) for item in refs for key,path in item.items()
                                       if key in ("image_path","video_path","audio_path") and path]
    if args.wan_bin: identity["wan_binary"],identity["wan_checkpoint"] = fingerprint_file(args.wan_bin),fingerprint_file(args.wan_weights)
    spec = work/"job.json"
    if args.resume:
        if not spec.is_file() or json.loads(spec.read_text()) != identity:
            raise ValueError("resume parameters or checkpoint identity differ from original job")
    else:
        work.mkdir(parents=True, exist_ok=False)
        spec.write_text(json.dumps(identity,indent=2),encoding="utf-8")
    print(f"Checkpoint: {checkpoint['bytes']/2**30:.2f} GiB across {len(checkpoint['shards'])} shards",flush=True)
    if shutil.which("nvidia-smi"):
        subprocess.run(["nvidia-smi","--query-gpu=index,name,memory.total,memory.free,driver_version",
                        "--format=csv,noheader"],check=False)
    prepared, manifest, sampled = work/"input.safetensors", work/"manifest.json", work/"sampled.safetensors"
    script = str(Path(__file__).resolve())
    common = ["--upstream", args.upstream, "--checkpoint-root", args.checkpoint_root,
              "--config", args.config, "--device", str(args.device)]
    if args.wan_bin:
        common += ["--wan-bin", args.wan_bin, "--wan-weights", args.wan_weights, "--wan-tile", str(args.wan_tile)]
    prep = [sys.executable, script, "prepare", *common, "--prompt", args.prompt,
            "--seconds", str(args.seconds), "--resolution", args.resolution, "--aspect", args.aspect,
            "--fps", str(args.fps), "--seed", str(args.seed)]
    if args.width is not None or args.height is not None:
        if args.width is None or args.height is None: raise ValueError("both width and height required")
        prep += ["--width",str(args.width),"--height",str(args.height)]
    if args.first_frame: prep += ["--first-frame", args.first_frame]
    if args.references: prep += ["--references", args.references]
    env = os.environ.copy()
    env["TELA_MAGI2_NATIVE_FP4"] = "1" if args.native_fp4 else "0"
    env["TELA_MAGI2_DENSE_FP4"] = "1" if args.dense_fp4 else "0"
    env["TELA_MAGI2_PREFETCH"] = "1" if args.prefetch else "0"
    env["TELA_MAGI2_VIDEO_WINDOW_ROWS"] = str(args.video_window_rows)
    env["TELA_MAGI2_VIDEO_ANCHOR_TILES"] = str(args.video_anchor_tiles)
    env["TELA_MAGI2_FULL_ATTENTION_EVERY"] = str(args.full_attention_every)
    env["TELA_MAGI2_EXPERT_GROUP"] = str(args.expert_group)
    env["TELA_MAGI2_ROW_CHUNK"] = str(args.row_chunk)
    env["TELA_MAGI2_EXPERT_CHUNK"] = str(args.expert_chunk)
    env["TELA_MAGI2_LAYER_CACHE"] = "1" if args.layer_cache else "0"
    env["TELA_MAGI2_GROUP_QUANT"] = "1" if args.group_quant else "0"
    env["TELA_MAGI2_CACHE_GIB"] = str(args.cache_gib)
    env["TELA_MAGI2_CACHE_RESERVE_GIB"] = str(args.cache_reserve_gib)
    env["TELA_MAGI2_LITECA"] = "1" if args.liteca else "0"
    env["TELA_MAGI2_LITECA_REQUIRE_SKIP"] = "1" if args.liteca_require_skip else "0"
    env["TELA_MAGI2_DENSE_CACHE_MIB"] = str(args.dense_cache_mib)
    env["TELA_MAGI2_LITECA_PHASE_IO"] = "1" if args.liteca_phase_io else "0"
    env["TELA_MAGI2_LITECA_STEP_CLOCK"] = "1" if args.liteca_step_clock else "0"
    env["TELA_MAGI2_LITECA_HYBRID"] = "1" if args.liteca_hybrid else "0"
    for label in ["warmup","refresh","rank","max_skip","video_error","audio_error","cache_gib","tail","audio_mix"]:
        env["TELA_MAGI2_LITECA_"+label.upper()] = str(getattr(args,"liteca_"+label))
    env["TELA_MAGI2_FP4_ATTN"] = "1" if args.fp4_attn else "0"
    env["TELA_MAGI2_ADAPTIVE_ATTN"] = "1" if args.sol_attn else "0"
    for label in ["tau","local_tiles","warmup","tail","min_rows"]:
        env["TELA_MAGI2_ADAPTIVE_"+label.upper()] = str(getattr(args,"adaptive_"+label))
    env["TELA_MAGI2_SPECTRAL_SCALE"] = str(args.spectral)
    env["TELA_MAGI2_SPECTRAL_SWITCH"] = str(args.spectral_switch_step)
    env["TELA_MAGI2_FUSED_EXPERT_IO"] = "1" if args.fused_experts else "0"
    env["TELA_MAGI2_ROOFLINE"] = "1" if args.roofline else "0"
    env["TELA_MAGI2_PCIE_GBPS"] = str(args.pcie_gbps)
    env["TELA_MAGI2_FP4_TFLOPS"] = str(args.fp4_tflops)
    if not args.no_step_checkpoints:
        env["TELA_MAGI2_STEP_DIR"] = str(work/"steps")
    else:
        env.pop("TELA_MAGI2_STEP_DIR",None)
    timings = {}
    def execute(name, command, extra_env=None):
        start=time.monotonic()
        subprocess.run(command,check=True,env=extra_env)
        timings[name]=time.monotonic()-start
        print(f"{name}: {timings[name]:.2f} s",flush=True)
    # Fresh temporary outputs within job directory, published only after
    # successful subprocess exit. Existing completed files never overwritten.
    if not (work/"prepared.ok").exists():
        with tempfile.TemporaryDirectory(prefix="prepare-",dir=work) as td:
            tp,tm=Path(td)/"input.safetensors",Path(td)/"manifest.json"
            execute("prepare",prep+["--tensors",str(tp),"--manifest",str(tm)])
            os.replace(tp,prepared);os.replace(tm,manifest)
            (work/"prepared.ok").touch(exist_ok=False)
    elif not prepared.is_file() or not manifest.is_file():
        raise ValueError("completed prepare marker but artifacts are missing")
    m = json.loads(manifest.read_text())
    for axis,value in zip(("T","H","W"),m["grid"]):env["TELA_MAGI2_GRID_"+axis]=str(value)
    if not (work/"sampled.ok").exists():
        with tempfile.TemporaryDirectory(prefix="sample-",dir=work) as td:
            temp=Path(td)/"sampled.safetensors"
            config = sampling_steps.sampler_config(Path(args.config), args.steps, Path(td))
            # Keep stable on-disk identities for resume. Map memory files only
            # inside the sampler child, after the encoder has released its RAM.
            wrapper = []
            if args.host_layers:
                wrapper = [sys.executable, str(Path(script).with_name("host_cache.py")), args.index,
                           "--config", args.config, "--target-layers", str(args.host_layers),
                           "--reserve", str(args.host_reserve_gib), "--touch-dense-seconds", str(args.touch_dense_seconds), "--"]
            execute("sample",[*wrapper, args.native_bin, str(config), "{index}" if wrapper else args.index,
                        str(prepared), str(temp), "--sample", str(m["video_rows"]), str(m["audio_rows"]),
                        str(m["locked_video_rows"]), str(m["valid_rows"]), str(args.device)],env)
            os.replace(temp,sampled)
            (work/"sampled.ok").touch(exist_ok=False)
    elif not sampled.is_file():
        raise ValueError("completed sample marker but artifact missing")
    # Decode in a process without any transformer CUDA allocations.
    with tempfile.TemporaryDirectory(prefix=".magi2-decode-",dir=output.parent) as td:
        temp=Path(td)/output.name
        execute("decode",[sys.executable, script, "decode", *common,
                    "--manifest", str(manifest), "--latents", str(sampled), "--output", str(temp)])
        # publish only if the requested destination is still new
        os.link(temp,output)
    (work/"timings.json").write_text(json.dumps(timings,indent=2),encoding="utf-8")
    print(f"Saved {output}",flush=True)


def common(p):
    p.add_argument("--upstream", required=True)
    p.add_argument("--checkpoint-root", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--wan-bin", help="opt-in Tela native Wan2.2 encoder + full decoder (replaces Turbo selection)")
    p.add_argument("--wan-weights", help="official Wan2.2 weights converted to safetensors")
    p.add_argument("--wan-tile", type=int, default=0)



def prompt_arguments(p):
    p.add_argument("--prompt", required=True)
    p.add_argument("--first-frame")
    p.add_argument("--references", help="file containing MAGI-2 reference-slot JSON")
    p.add_argument("--seconds", type=float, default=5)
    p.add_argument("--resolution", choices=("540p", "720p"), default="540p")
    p.add_argument("--aspect", choices=("16:9","9:16","4:3","3:4","1:1","21:9"), default="16:9")
    p.add_argument("--width",type=int,help="custom non-official geometry; paired with --height")
    p.add_argument("--height",type=int)
    p.add_argument("--fps", type=float, choices=(12.5,25.0), default=12.5)
    p.add_argument("--seed", type=int, default=42)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare"); common(prep); prompt_arguments(prep)
    prep.add_argument("--tensors", required=True); prep.add_argument("--manifest", required=True); prep.set_defaults(fn=prepare)
    dec = sub.add_parser("decode"); common(dec)
    dec.add_argument("--latents", required=True); dec.add_argument("--manifest", required=True); dec.add_argument("--output", required=True)
    dec.set_defaults(fn=decode)
    both = sub.add_parser("run"); common(both); prompt_arguments(both)
    sampling_steps.add_steps(both)
    both.add_argument("--native-bin", required=True); both.add_argument("--index", required=True)
    both.add_argument("--profile", choices=("reference","pro6000"),default="reference",help="pro6000: experimental Blackwell NVFP4 speed profile")
    both.add_argument("--cache-reserve-gib", type=int, default=32)
    both.add_argument("--no-step-checkpoints", action="store_true", help="disable per-Euler-step resumable latent files")
    both.add_argument("--resume", action="store_true", help="resume a matching interrupted job")
    both.add_argument("--layer-cache", action="store_true", help="preload whole routed NVFP4 expert layers, coldest first, within --cache-gib")
    both.add_argument("--host-layers", type=int, default=0, help="Linux only. Target total MoE shards in RAM including those in /dev/shm")
    both.add_argument("--host-reserve-gib", type=float, default=8, help="minimum available RAM after placement")
    both.add_argument("--touch-dense-seconds", type=float, default=0, help="refresh shared file-backed dense pages at this interval")
    both.add_argument("--dense-cache-mib", type=int, default=0, help="separate VRAM budget for packed non-MoE MLPs")
    both.add_argument("--group-quant", action="store_true", help="quantize all active rows per expert group together, requires --fused-experts")
    both.add_argument("--cache-gib", type=int, default=0, help="opt into a stable packed expert VRAM cache (requires --native-fp4)")
    both.add_argument("--prefetch", action="store_true", help="opt into unvalidated pinned double-buffer expert prefetch")
    both.add_argument("--native-fp4", action="store_true", help="opt into unvalidated Blackwell FP4 routed expert GEMM")
    both.add_argument("--dense-fp4", action="store_true", help="opt into packed dense NVFP4 GEMM")
    both.add_argument("--video-window-rows", type=int, default=0, help="approximate local video attention; 0 keeps full attention")
    both.add_argument("--video-anchor-tiles", type=int, default=0)
    both.add_argument("--full-attention-every", type=int, default=4)
    both.add_argument("--expert-group", type=int, default=1, help="grouped SM120 native FP4 GEMMs; requires --native-fp4")
    both.add_argument("--row-chunk", type=int, default=1024)
    both.add_argument("--expert-chunk", type=int, default=1024)
    both.add_argument("--liteca", action="store_true", help="opt-in experimental mHC-aware LiteCa step caching")
    both.add_argument("--liteca-require-skip", action="store_true", help="benchmark only, fail when no skip is possible")
    both.add_argument("--liteca-hybrid", action="store_true", help="experimental audio mHC plus last full video velocity, requires --liteca")
    both.add_argument("--liteca-step-clock", action="store_true", help="use Tela step-index weights for fit and forecast")
    both.add_argument("--liteca-phase-io", action="store_true", help="phase rank-1 full LiteCa storage across projection and transformer passes")
    both.add_argument("--liteca-tail", type=int, default=1, help="number of final full steps")
    both.add_argument("--liteca-audio-mix", type=float, default=1., help="hybrid or phased audio forecast weight in (0,1]")
    both.add_argument("--liteca-warmup", type=int, default=4, help="full steps used to observe actual mHC gates")
    both.add_argument("--liteca-refresh", type=int, default=3, help="periodic full-anchor interval")
    both.add_argument("--liteca-rank", type=int, default=2, help="number of low-rank gate correction banks")
    both.add_argument("--liteca-max-skip", type=int, default=1, help="maximum consecutive forecast steps")
    both.add_argument("--liteca-video-error", type=float, default=0.15, help="observed video relative RMS velocity error threshold")
    both.add_argument("--liteca-audio-error", type=float, default=0.10, help="observed audio relative RMS velocity error threshold")
    both.add_argument("--liteca-cache-gib", type=int, default=24, help="cap for compact LiteCa device history and working buffers")
    both.add_argument("--fp4-attn",action="store_true",help="native Blackwell NVFP4 GQA for generated queries (independent alternative to Sol-style sparse)")
    both.add_argument("--sol-attn", action="store_true", help="experimental Sol-style online routing with pooled omitted-key mass")
    both.add_argument("--adaptive-tau",type=float,default=1.0)
    both.add_argument("--adaptive-local-tiles",type=int,default=1)
    both.add_argument("--adaptive-warmup",type=int,default=2)
    both.add_argument("--adaptive-tail",type=int,default=2)
    both.add_argument("--adaptive-min-rows",type=int,default=8192)
    both.add_argument("--spectral",type=float,nargs="?",const=0.65,default=0.0,help="native two-stage DCT video-only coarse-to-fine scale")
    both.add_argument("--spectral-switch-step",type=int,default=4)
    both.add_argument("--fused-experts",action="store_true",help="batch gather, SwiGLU, and scatter; deterministic top-k combine")
    both.add_argument("--roofline",action="store_true",help="choose expert microbatch/ring from estimated transfer and compute rates")
    both.add_argument("--pcie-gbps",type=float,default=32.0,help="assumed effective GB/s (not a benchmark)")
    both.add_argument("--fp4-tflops",type=float,default=120.0,help="assumed effective expert TFLOP/s (not peak)")
    both.add_argument("--workdir", required=True); both.add_argument("--output", required=True); both.set_defaults(fn=run)
    args = p.parse_args()
    if args.command == "run":
        try:
            args.steps = sampling_steps.resolve_steps(args.steps)
        except (OSError, KeyError, ValueError) as exc:
            p.error(str(exc))
    if bool(args.wan_bin) != bool(args.wan_weights):
        p.error("--wan-bin and --wan-weights must be supplied together")
    args.fn(args)


if __name__ == "__main__":
    main()
