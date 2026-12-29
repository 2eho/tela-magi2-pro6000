"""Back selected disk shards by sealed Linux memory files for one command.
The original model files stay unchanged. A temporary index directory with the
same names links to the new files and to any shards already in shared memory.
"""

import argparse
import concurrent.futures
import ctypes
import fcntl
import json
import mmap
import os
import resource
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from typing import TYPE_CHECKING

G = 1 << 30
LOW_BIT = bytes(x & 1 for x in range(256))


def free() -> int:
    vals = dict(
        line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
    )
    amount = int(vals["MemAvailable"].split()[0]) * 1024
    limit = Path("/sys/fs/cgroup/memory.max")
    if limit.exists() and limit.read_text().strip().isdigit():
        stat = dict(
            line.split()
            for line in limit.with_name("memory.stat").read_text().splitlines()
        )
        avail = int(limit.read_text()) - int(
            limit.with_name("memory.current").read_text()
        )
        amount = min(
            amount, avail + max(0, int(stat["file"]) - int(stat.get("shmem", 0)))
        )
    return amount


def heat(p: Path) -> float:
    page = os.sysconf("SC_PAGE_SIZE")
    with p.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY) as b:
        count = (len(b) + page - 1) // page
        v = (ctypes.c_ubyte * count)()
        addr = ctypes.addressof(ctypes.c_char.from_buffer(b))
        if ctypes.CDLL(None, use_errno=True).mincore(
            ctypes.c_void_p(addr), ctypes.c_size_t(len(b)), v
        ):
            raise OSError(ctypes.get_errno(), "mincore")
        return sum(bytes(v).translate(LOW_BIT)) / count


def already_sealed(path: Path) -> bool:
    """Reuse immutable Linux memory files from a parent placement process."""
    if not path.is_symlink():
        return False
    with path.open("rb") as f:
        try:
            seals = fcntl.fcntl(f.fileno(), fcntl.F_GET_SEALS)
        except OSError:
            return False
    required = fcntl.F_SEAL_WRITE | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK
    return seals & required == required


def copy_to_ram(p: Path, fd: int) -> int:
    with p.open("rb", buffering=0) as source:
        size = os.fstat(source.fileno()).st_size
        off = 0
        while off < size:
            n = os.sendfile(fd, source.fileno(), off, min(16 << 20, size - off))
            if not n:
                raise EOFError(p)
            off += n
        if os.fstat(fd).st_size != size:
            raise OSError("size mismatch for " + str(p))
        fcntl.fcntl(
            fd,
            fcntl.F_ADD_SEALS,
            fcntl.F_SEAL_GROW
            | fcntl.F_SEAL_SHRINK
            | fcntl.F_SEAL_WRITE
            | fcntl.F_SEAL_SEAL,
        )
        os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return fd


def dense_regions(path: Path, files: ExitStack):
    """Select file-backed layer data left after expert and packed MLP staging."""
    length = path.stat().st_size
    with path.open("rb") as source:
        count = int.from_bytes(source.read(8), "little")
        if not 0 < count <= min(length - 8, 100_000_000):
            raise ValueError(f"invalid safetensors header in {path.name}")
        header = json.loads(source.read(count))
        mapping = files.enter_context(mmap.mmap(source.fileno(), 0, access=mmap.ACCESS_READ))
    for name, meta in header.items():
        if not name.startswith("block.layers."):
            continue
        if any(part in name for part in (
            ".mlp.moe_mlp.W_gate_up.weight", ".mlp.moe_mlp.W_down.weight",
            ".mlp.gate_up_proj.weight", ".mlp.down_proj.weight",
        )):
            continue
        start, end = meta["data_offsets"]
        if not 0 <= start <= end <= length - count - 8:
            raise ValueError(f"invalid offsets for {name}")
        if start < end:
            yield mapping, count + 8 + start, count + 8 + end


def maintain_dense(paths: list[Path], interval: float, files: ExitStack) -> int:
    """Touch a byte per shared page. Do not pin pages or copy the weights."""
    regions = [part for path in paths for part in dense_regions(path, files)]
    amount = sum(end - start for _, start, end in regions)
    if not regions:
        return 0
    if amount >= free():
        raise MemoryError("insufficient host memory for the selected dense regions")
    page = os.sysconf("SC_PAGE_SIZE")
    stop = threading.Event()

    def visit():
        for mapping, start, end in regions:
            # A strided bytes slice touches the pages in C and leaves them reclaimable.
            _ = mapping[start:end:page]

    def refresh():
        while not stop.wait(interval):
            visit()

    visit()
    worker = files.enter_context(concurrent.futures.ThreadPoolExecutor(max_workers=1))
    future = worker.submit(refresh)
    # Stop before joining the worker, then close the mappings in the outer stack.
    files.callback(future.result)
    files.callback(stop.set)
    return amount


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("index", type=Path)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--target-layers",
        type=int,
        help="total routed shards in memory, including existing /dev/shm shards",
    )
    group.add_argument(
        "--copies",
        type=int,
        help="number of additional whole routed layer shards to keep in RAM",
    )
    ap.add_argument(
        "--reserve", type=float, default=8, help="minimum system memory left in GiB"
    )
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument(
        "--touch-dense-seconds", type=float, default=0,
        help="opt in to refreshing uncached dense layer pages during the command",
    )
    ap.add_argument(
        "--placement",
        choices=("warm", "suffix"),
        default="warm",
        help="prefer already cached files, or hold the last routed shards for reproducible benchmarks",
    )
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--steps", type=int, help="set sampling steps in a temporary {config} file")
    ap.add_argument("--record", type=Path)
    if "--" not in sys.argv:
        ap.parse_args()
        ap.error("supply -- and a command using {index} or {root}")
    cut = sys.argv.index("--")
    args = ap.parse_args(sys.argv[1:cut])
    cmd = sys.argv[cut + 1 :]
    if not cmd or not any(z in cmd for z in ("{index}", "{root}")):
        ap.error("command needs {index} or {root}")
    if args.steps is not None and ("{config}" not in cmd or not 1 <= args.steps <= 2**31 - 1):
        ap.error("--steps needs a positive 32-bit count and a {config} argument")
    if (
        not sys.platform.startswith("linux")
        or not 1 <= args.workers <= 16
        or not args.reserve >= 2
        or (args.touch_dense_seconds and not 0.1 <= args.touch_dense_seconds <= 60)
    ):
        ap.error("invalid settings or OS")
    t = time.monotonic()
    parent = args.index.absolute().parent
    if args.record and (args.record.exists() or args.record.is_symlink()):
        ap.error("record already exists")
    weights = json.loads(args.index.read_text())["weight_map"]
    names = set(weights.values())
    if any(Path(x).name != x or not x.endswith(".safetensors") for x in names):
        raise ValueError("invalid shard name")
    moe = json.loads(args.config.read_text())["arch_config"]["moe_config"]["moe_layers"]
    routed = {
        parent / weights[f"block.layers.{i}.mlp.moe_mlp.W_down.weight"] for i in moe
    }
    if len(routed) != len(moe):
        raise ValueError("requires one NVFP4 MoE layer per shard")
    shm = Path("/dev/shm")
    existing = set()
    if shm.is_dir() and os.path.ismount(shm):
        existing = {p for p in routed if p.stat().st_dev == shm.stat().st_dev}
    existing.update(p for p in routed - existing if already_sealed(p))
    sizes = {p: p.stat().st_size for p in routed}
    eligible = sorted(routed - existing)
    if args.target_layers is not None:
        if not 0 <= args.target_layers <= len(routed):
            ap.error("invalid host layer target")
        args.copies = max(0, args.target_layers - len(existing))
    if not 0 <= args.copies <= len(eligible):
        ap.error("requested host placement exceeds available shards")
    order = (
        sorted(eligible, key=lambda p: -heat(p))
        if args.placement == "warm"
        else list(reversed(eligible))
    )
    targets = order[: args.copies]
    gpu = order[args.copies :]
    extra = sum(sizes[p] for p in targets)
    print(
        "host cache",
        len(existing),
        "existing, add",
        len(targets),
        round(extra / G, 3),
        "GiB, remaining on disk",
        len(gpu),
        "avail",
        round(free() / G, 2),
        flush=True,
    )
    if free() < extra + args.reserve * G:
        raise MemoryError("host RAM reserve would be exceeded")
    info = {
        "placement": args.placement,
        "copies": [p.name for p in targets],
        "shared": sorted(p.name for p in existing),
        "disk": [p.name for p in gpu],
        "additional_GiB": extra / G,
    }
    with tempfile.TemporaryDirectory(prefix="magi2-map-") as name:
        directory = Path(name)
        index = directory / args.index.name
        index.write_bytes(args.index.read_bytes())
        if args.steps is not None:
            if TYPE_CHECKING or __package__:
                from . import sampling_steps
            else:
                import sampling_steps

            config = sampling_steps.sampler_config(args.config, args.steps, directory)
            cmd = [str(config) if x == "{config}" else x for x in cmd]
            info["steps"] = args.steps
        live = {}
        with ExitStack() as files:
            for p in targets:
                fd = os.memfd_create(
                    "magi2-weight", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING
                )
                files.callback(os.close, fd)
                live[p] = fd
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.workers
            ) as pool:
                future = {pool.submit(copy_to_ram, p, live[p]): p for p in targets}
                for completed, f in enumerate(
                    concurrent.futures.as_completed(future), 1
                ):
                    p = future[f]
                    f.result()
                    print(
                        f"host {completed}/{len(targets)} {p.name} {time.monotonic() - t:.2f}s free={free() / G:.2f} GiB",
                        flush=True,
                    )
            for p in sorted(parent / x for x in names):
                src = (
                    Path("/proc") / str(os.getpid()) / "fd" / str(live[p])
                    if p in live
                    else p
                )
                dest = directory / p.name
                dest.symlink_to(src)
                if dest.stat().st_size != p.stat().st_size:
                    raise OSError(str(p))
            # Hint to the OS that only the remaining checkpoint shards should be cold.
            # This also makes the in-engine cold-first ranking choose these disk shards.
            for p in gpu:
                with p.open("rb") as fh:
                    os.posix_fadvise(fh.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            if args.touch_dense_seconds:
                paths = sorted({parent / x for x in names} - existing - set(targets))
                amount = maintain_dense(paths, args.touch_dense_seconds, files)
                info.update(dense_GiB=amount / G, touch_dense_seconds=args.touch_dense_seconds)
                print("refreshing dense pages GiB", round(amount / G, 3), flush=True)
            host_s = time.monotonic() - t
            host_read = resource.getrusage(resource.RUSAGE_SELF).ru_inblock / 2**21
            info.update(host_s=host_s, host_read_GiB=host_read)
            if args.record:
                args.record.write_text(json.dumps(info, indent=1))
            print(
                "host ready seconds",
                round(host_s, 3),
                "read GiB",
                round(host_read, 3),
                "free",
                round(free() / G, 3),
                flush=True,
            )
            command = [
                str(index) if x == "{index}" else str(directory) if x == "{root}" else x
                for x in cmd
            ]
            code = subprocess.run(command, check=False).returncode
            total_s = time.monotonic() - t
            info.update(total_s=total_s, exit=code)
            if args.touch_dense_seconds:
                total_read = resource.getrusage(resource.RUSAGE_SELF).ru_inblock / 2**21
                info["refresh_read_GiB"] = total_read - host_read
            if args.record:
                args.record.write_text(json.dumps(info, indent=1))
            print("combined", round(total_s, 3), "s, exit", code, flush=True)
            return code


if __name__ == "__main__":
    sys.exit(main())
