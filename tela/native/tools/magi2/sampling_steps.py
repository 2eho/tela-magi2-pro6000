"""Resolve the job schedule without changing the upstream MAGI-2 configuration."""

import argparse
import json
from pathlib import Path

SETTINGS = Path(__file__).resolve().with_name("pro6000.json")


def add_steps(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--steps", metavar="N|config",
        help="positive Euler step count (default from pro6000.json), or 'config' to keep the model setting",
    )


def resolve_steps(request: str | None, profile: dict | None = None) -> int | None:
    if request == "config":
        return None
    if request is None:
        if profile is None or "default_steps" not in profile:
            profile = json.loads(SETTINGS.read_text())
        steps = profile["default_steps"]
    else:
        steps = int(request)
    if type(steps) is not int or not 1 <= steps <= 2**31 - 1:
        raise ValueError("steps must be a positive 32-bit integer")
    return steps


def sampler_config(source: Path, steps: int | None, directory: Path) -> Path:
    if steps is None:
        return source
    config = json.loads(source.read_text())
    config["evaluation_config"]["num_inference_steps"] = steps
    target = directory / "sampler-config.json"
    with target.open("x", encoding="utf-8") as out:
        json.dump(config, out, indent=2, allow_nan=False)
    return target
