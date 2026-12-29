# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy", "safetensors"]
# ///
"""Compare MAGI-2 Base sampler outputs using the matching prepared manifest."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import TypedDict

import numpy as np
from safetensors.numpy import load_file


class Delta(TypedDict):
    relative_L2: float | None
    cosine: float | None
    max_abs: float
    changed: int


class Comparison(TypedDict):
    latent_sha256: list[str]
    video: Delta | None
    audio: Delta | None
    locked_same: bool
    remaining_rows_same: bool
    video_padding_same: bool


def measure(base, new) -> Delta | None:
    if not base.size:
        return None
    x = base.ravel().astype(np.float64)
    y = new.ravel().astype(np.float64)
    delta = x - y
    nx, ny = float(np.linalg.norm(x)), float(np.linalg.norm(y))
    return {
        "relative_L2": float(np.linalg.norm(delta)) / nx if nx else None,
        "cosine": float(np.dot(x, y)) / (nx * ny) if nx and ny else None,
        "max_abs": float(np.max(np.abs(delta))),
        "changed": int(np.count_nonzero(delta)),
    }


def compare(meta, base, new) -> Comparison:
    grid = meta["grid"]
    v, a, locked, width, valid, rows = (
        int(meta[k]) for k in (
            "video_rows", "audio_rows", "locked_video_rows", "channels", "valid_rows", "rows"
        )
    )
    if not (len(grid) == 3 and min(grid) > 0 and math.prod(grid) == v
            and 0 <= locked <= v and 0 < width <= 64 and a >= 0 and v + a <= valid <= rows):
        raise ValueError("invalid MAGI-2 Base sequence geometry")
    hashes: list[str] = []
    for t in (base, new):
        if t.shape != (rows, 64) or t.dtype != np.float32 or not np.isfinite(t).all():
            raise ValueError("expected finite FP32 sampler latents with shape (rows, 64)")
        hashes.append(hashlib.sha256(t.tobytes()).hexdigest())
    return {
        "latent_sha256": hashes,
        "video": measure(base[locked:v, :width], new[locked:v, :width]),
        "audio": measure(base[v:v+a], new[v:v+a]),
        "locked_same": bool(np.array_equal(base[:locked], new[:locked])),
        "remaining_rows_same": bool(np.array_equal(base[v+a:], new[v+a:])),
        "video_padding_same": bool(np.array_equal(base[:v, width:], new[:v, width:])),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    args = p.parse_args()
    result = compare(
        json.loads(args.manifest.read_text(encoding="utf-8")),
        load_file(str(args.baseline))["latents"],
        load_file(str(args.candidate))["latents"],
    )
    print(json.dumps(result, indent=2, allow_nan=False))
