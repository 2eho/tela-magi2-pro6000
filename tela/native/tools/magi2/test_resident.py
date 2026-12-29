"""CPU contract tests for the opt-in MAGI-2 Linux host placement helper."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from functools import cached_property
from pathlib import Path

ROOT = Path(__file__).resolve().parent


class TemporaryCase(unittest.TestCase):
    @cached_property
    def dir(self) -> Path:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return Path(temp.name)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux memfd needed")
class Placement(TemporaryCase):
    @property
    def index(self) -> Path:
        return self.dir / "model.safetensors.index.json"

    @property
    def cfg(self) -> Path:
        return self.dir / "config.json"

    @cached_property
    def weights(self) -> dict[str, str]:
        return {
            f"block.layers.{layer}.mlp.moe_mlp.W_down.weight": f"model-{layer}.safetensors"
            for layer in (2, 3, 4)
        }

    def setUp(self) -> None:
        self.cfg.write_text(
            json.dumps({"arch_config": {"moe_config": {"moe_layers": [2, 3, 4]}}})
        )
        self.index.write_text(json.dumps({"weight_map": self.weights}))
        for name in self.weights.values():
            (self.dir / name).write_bytes(name.encode() * 13107)

    def run_command(self, *opts, probe="pass"):
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "host_cache.py"),
                str(self.index),
                "--config",
                str(self.cfg),
                "--reserve",
                "2",
                *opts,
                "--",
                sys.executable,
                "-c",
                probe,
                "{index}",
                "{root}",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_read_and_sealing(self):
        report = self.dir / "stats.json"
        res = self.run_command(
            "--target-layers",
            "2",
            "--record",
            str(report),
            probe="""
from pathlib import Path
import sys,fcntl,os,json
index=Path(sys.argv[1])
assert index.parent == Path(sys.argv[2])
count=0
for name in json.loads(index.read_text())['weight_map'].values():
    p=index.parent/name
    assert p.read_bytes()==name.encode()*13107
    if os.readlink(p).startswith('/proc/'):
        with p.open('rb') as f:
            assert fcntl.fcntl(f,fcntl.F_GET_SEALS) & fcntl.F_SEAL_WRITE
        count+=1
assert count==2
print(index)
""",
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertEqual(len(json.loads(report.read_text())["copies"]), 2)
        tmp = next(s for s in res.stdout.splitlines() if s.endswith(self.index.name))
        self.assertFalse(Path(tmp).parent.exists())
        for name in self.weights.values():
            self.assertEqual((self.dir / name).read_bytes(), name.encode() * 13107)

    def test_exit_status(self):
        self.assertEqual(
            self.run_command("--copies", "0", probe="raise SystemExit(17)").returncode,
            17,
        )

    def test_suffix_placement(self):
        report = self.dir / "placement.json"
        r = self.run_command(
            "--placement", "suffix", "--target-layers", "2", "--record", str(report)
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        info = json.loads(report.read_text())
        self.assertEqual(info["placement"], "suffix")
        self.assertEqual(info["disk"], ["model-2.safetensors"])
        self.assertEqual(len(info["copies"]), 2)

    def test_preflight(self):
        for flags in (
            ("--copies", "4"),
            ("--copies", "1", "--reserve", "10000000"),
            ("--workers", "0", "--copies", "1"),
            ("--target-layers", "-1"),
        ):
            self.assertNotEqual(self.run_command(*flags).returncode, 0)

    def test_unsafe_index(self):
        self.weights[next(iter(self.weights))] = "../outside.safetensors"
        self.index.write_text(json.dumps({"weight_map": self.weights}))
        self.assertIn("invalid shard name", self.run_command("--copies", "1").stderr)

    def test_help(self):
        r = subprocess.run(
            [sys.executable, str(ROOT / "host_cache.py"), "--help"],
            check=False,
            capture_output=True,
        )
        self.assertEqual(r.returncode, 0)


class Launcher(TemporaryCase):
    @property
    def out(self) -> Path:
        return self.dir / "out.safetensors"

    @property
    def a(self) -> Path:
        return self.dir / "a"

    @property
    def b(self) -> Path:
        return self.dir / "b"

    def setUp(self) -> None:
        for d in (self.a, self.b):
            d.mkdir()
            (d / "input.safetensors").write_bytes(b"dry run")
            meta = {
                "grid": [2, 3, 4],
                "video_rows": 24,
                "audio_rows": 3,
                "locked_video_rows": 0,
                "valid_rows": 29,
                "rows": 30,
            }
            (d / "manifest.json").write_text(json.dumps(meta))

    def launch(self, *flags):
        m = self.a / "manifest.json"
        return subprocess.run(
            [
                sys.executable,
                str(ROOT / "resident.py"),
                "--dry-run",
                "--native-bin",
                sys.executable,
                "--config",
                str(m),
                "--index",
                str(m),
                "--job",
                str(self.a),
                str(self.out),
                *map(str, flags),
            ],
            env={**os.environ, "TELA_MAGI2_LITECA": "1"},
            check=False,
            capture_output=True,
            text=True,
        )

    def test_batch_profile(self):
        r = self.launch(
            "--preset",
            "grouped",
            "--placement",
            "suffix",
            "--job",
            self.b,
            self.dir / "second",
        )
        self.assertEqual(r.returncode, 0, r.stderr)
        plan = json.loads(r.stdout)
        self.assertEqual(plan["sampler"]["TELA_MAGI2_GROUP_QUANT"], "1")
        self.assertNotIn("TELA_MAGI2_LITECA", plan["sampler"])
        self.assertEqual(plan["command"][-4], "--next")
        self.assertIn("suffix", plan["command"])
        self.assertFalse(self.out.exists())

    def test_experimental_cache_is_explicit(self):
        r = self.launch("--preset", "grouped", "--experiment", "hybrid-trial")
        self.assertEqual(r.returncode, 0, r.stderr)
        opts = json.loads(r.stdout)["sampler"]
        self.assertEqual(opts["TELA_MAGI2_LITECA"], "1")
        self.assertEqual(opts["TELA_MAGI2_LITECA_HYBRID"], "1")
        self.assertEqual(opts["TELA_MAGI2_GROUP_QUANT"], "1")
        self.assertEqual(opts["TELA_MAGI2_CACHE_GIB"], "88")
        self.assertAlmostEqual(float(opts["TELA_MAGI2_LITECA_AUDIO_ERROR"]), 0.2)
        self.assertNotEqual(self.launch("--experiment", "no-such-mode").returncode, 0)

    def test_tail_is_the_only_difference(self):
        def options(name):
            r = self.launch("--preset", "grouped", "--experiment", name)
            self.assertEqual(r.returncode, 0, r.stderr)
            return json.loads(r.stdout)["sampler"]
        a, b = options("hybrid-trial"), options("hybrid-tail2")
        self.assertEqual(a.pop("TELA_MAGI2_LITECA_TAIL"), "5")
        self.assertEqual(b.pop("TELA_MAGI2_LITECA_TAIL"), "2")
        self.assertEqual(a, b)

    def test_step_clock_is_the_only_change(self):
        plans = []
        for name in ("hybrid-tail2", "hybrid-step2"):
            r = self.launch("--preset", "grouped", "--experiment", name)
            self.assertEqual(r.returncode, 0, r.stderr)
            plans.append(json.loads(r.stdout)["sampler"])
        self.assertEqual(plans[1].pop("TELA_MAGI2_LITECA_STEP_CLOCK"), "1")
        self.assertEqual(*plans)

    def test_skip_guard_is_benchmark_only(self):
        self.assertNotEqual(self.launch("--require-skip").returncode, 0)
        r = self.launch("--experiment", "hybrid-trial", "--require-skip")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(json.loads(r.stdout)["sampler"]["TELA_MAGI2_LITECA_REQUIRE_SKIP"], "1")

    def test_hybrid_requires_audio(self):
        path = self.a / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["audio_rows"] = 0
        path.write_text(json.dumps(manifest))
        self.assertEqual(self.launch().returncode, 0)
        r = self.launch("--experiment", "hybrid-trial")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("generated audio", r.stderr)

    def test_invalid_output(self):
        for args in (("--record", self.out), ("--job", self.b, self.out)):
            self.assertNotEqual(self.launch(*args).returncode, 0)
        self.out.write_bytes(b"keep")
        self.assertNotEqual(self.launch().returncode, 0)
        self.assertEqual(self.out.read_bytes(), b"keep")

    def test_mixed_grid(self):
        path = self.b / "manifest.json"
        m = json.loads(path.read_text())
        m["grid"] = [3, 2, 4]
        path.write_text(json.dumps(m))
        r = self.launch("--job", self.b, self.dir / "second")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("identical video grid", r.stderr)


if __name__ == "__main__":
    unittest.main()
