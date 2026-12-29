"""Run prepared MAGI-2 jobs serially with one NVFP4 weight load on Linux."""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build(args):
    profile = json.loads(args.settings.read_text())
    values = {**profile["base"], **profile["presets"][args.preset]}
    if args.experiment:
        values.update(profile["experimental"][args.experiment])
    if values.get("LITECA_STEP_CLOCK") and not values.get("LITECA_HYBRID"):
        raise ValueError("LiteCa step clock requires hybrid mode")
    if args.require_skip:
        if not values.get("LITECA") or values.get("LITECA_MAX_SKIP", 1) <= 0:
            raise ValueError("--require-skip needs enabled LiteCa with a positive skip limit")
        values["LITECA_REQUIRE_SKIP"] = 1
    if not all(
        re.fullmatch("[A-Z][A-Z_0-9]*", k)
        and type(v) in (int, float)
        and math.isfinite(v)
        for k, v in values.items()
    ):
        raise ValueError("expected numeric MAGI-2 sampler settings")
    if (
        args.device < 0
        or type(profile["host_layers"]) is not int
        or profile["host_layers"] < 0
    ):
        raise ValueError("invalid device or host layer count")
    if not os.access(args.native_bin, os.X_OK) or not args.native_bin.is_file():
        raise ValueError(f"missing executable: {args.native_bin}")
    env = {k: v for k, v in os.environ.items() if not k.startswith("TELA_MAGI2_")}
    env.update({"TELA_MAGI2_" + k: str(v) for k, v in values.items()})
    cmd = [
        sys.executable,
        str(HERE / "host_cache.py"),
        str(args.index.resolve(strict=True)),
        "--config",
        str(args.config.resolve(strict=True)),
        "--target-layers",
        str(profile["host_layers"]),
        "--placement",
        args.placement,
    ]
    outputs = set()
    if args.record:
        if (
            args.record.exists()
            or args.record.is_symlink()
            or not args.record.parent.is_dir()
        ):
            raise ValueError(
                f"record must be a new file in an existing directory: {args.record}"
            )
        outputs.add(args.record.resolve())
        cmd += ["--record", str(args.record)]
    cmd += [
        "--",
        str(args.native_bin.resolve(strict=True)),
        str(args.config.resolve(strict=True)),
        "{index}",
    ]
    layout = None
    for src, dst in args.job:
        src = src.resolve(strict=True)
        m = json.loads((src / "manifest.json").read_text())
        x = src / "input.safetensors"
        if not x.is_file() or not x.stat().st_size:
            raise ValueError(f"missing input tensors in {src}")
        if (
            dst.exists()
            or dst.is_symlink()
            or dst.resolve() in outputs
            or not dst.parent.is_dir()
        ):
            raise ValueError(
                f"output must be new, unique and in an existing directory: {dst}"
            )
        outputs.add(dst.resolve())
        v, a, locked, valid = (
            int(m[k])
            for k in ("video_rows", "audio_rows", "locked_video_rows", "valid_rows")
        )
        t, h, w = map(int, m["grid"])
        if (
            min(t, h, w) < 1
            or v != t * h * w
            or not 0 <= locked <= v
            or a < 0
            or v + a > valid
            or valid > int(m["rows"])
        ):
            raise ValueError(f"invalid geometry in {src}")
        if values.get("LITECA_HYBRID") and (
            not a or not values.get("LITECA") or values.get("LITECA_MAX_SKIP", 1) > 1
        ):
            raise ValueError("hybrid requires LiteCa, generated audio and at most one consecutive skip")
        key = (v, a, locked, t, h, w)
        if layout is None:
            layout = key
            env.update(
                {
                    "TELA_MAGI2_GRID_" + k: str(z)
                    for k, z in zip(("T", "H", "W"), (t, h, w), strict=True)
                }
            )
            cmd += [
                str(x),
                str(dst.absolute()),
                "--sample",
                str(v),
                str(a),
                str(locked),
                str(valid),
                str(args.device),
            ]
        else:
            if key != layout:
                raise ValueError(
                    "batch requires identical video grid, audio count and locked prefix"
                )
            cmd += ["--next", str(x), str(dst.absolute()), str(valid)]
    return cmd, env


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--settings", type=Path, default=HERE / "pro6000.json")
    p.add_argument("--placement", choices=("warm", "suffix"), default="warm")
    p.add_argument(
        "--preset",
        default="original-order",
        help="select a preset in the settings JSON",
    )
    p.add_argument(
        "--experiment",
        help="explicitly add an experimental override from the settings JSON (approximate)",
    )
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--index", required=True, type=Path)
    p.add_argument("--native-bin", required=True, type=Path)
    p.add_argument("--device", type=int, default=0)
    p.add_argument(
        "--job",
        action="append",
        type=Path,
        metavar=("PREPARED_DIR", "OUTPUT"),
        nargs=2,
        required=True,
    )
    p.add_argument(
        "--record", type=Path, help="new JSON file for placement and elapsed times"
    )
    p.add_argument(
        "--require-skip", action="store_true",
        help="benchmark only, exit on cache fallback or no eligible skips before the tail",
    )
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    try:
        cmd, env = build(args)
    except (KeyError, TypeError, ValueError, OSError, OverflowError) as e:
        p.error(str(e))
    print(
        json.dumps(
            {
                "command": cmd,
                "sampler": {
                    k: v for k, v in env.items() if k.startswith("TELA_MAGI2_")
                },
            },
            indent=2,
        ),
        flush=True,
    )
    if args.dry_run:
        return 0
    return subprocess.run(cmd, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
