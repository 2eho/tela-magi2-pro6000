"""CPU contract tests for the opt-in MAGI-2 Linux host placement helper."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, cast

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
                "{config}",
            ],
            text=True,
            capture_output=True,
            check=False,
        )

    def test_sampling_override_is_private_to_the_command(self):
        model = json.loads(self.cfg.read_text())
        model["evaluation_config"] = {"num_inference_steps": 16, "shift": 7}
        self.cfg.write_text(json.dumps(model))
        run = self.run_command(
            "--copies", "0", "--steps", "25",
            probe="import json, sys; print(json.dumps(json.load(open(sys.argv[3]))))",
        )
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(json.loads(self.cfg.read_text()), model)
        model["evaluation_config"]["num_inference_steps"] = 25
        self.assertIn(model, [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")])

    def test_dense_page_refresh_is_selective_and_shuts_down(self):
        report = self.dir / "stats.json"
        for name in self.weights.values():
            h = json.dumps({
                "block.layers.0.attention.q.weight": {"data_offsets": [0, 8192]},
                "block.layers.0.mlp.gate_up_proj.weight": {"data_offsets": [8192, 8448]},
                "block.layers.0.mlp.moe_mlp.W_down.weight_scale": {"data_offsets": [8448, 8704]},
            }).encode()
            (self.dir / name).write_bytes(len(h).to_bytes(8, "little") + h + bytes(8704))
        run = self.run_command(
            "--target-layers", "1", "--touch-dense-seconds", "0.1", "--record", report,
            probe="import sys; sys.exit(7)",
        )
        self.assertEqual(run.returncode, 7, run.stderr)
        meta = json.loads(report.read_text())
        self.assertEqual(meta["dense_GiB"] * 2**30, 2 * 8192)
        self.assertIn("refresh_read_GiB", meta)

    def test_bad_dense_header_and_interval_fail_before_child(self):
        for value in ("-1", "nan", "0.01", "0.5"):
            run = self.run_command(
                "--target-layers", "1", "--touch-dense-seconds", value,
                probe="print('child started')",
            )
            self.assertNotEqual(run.returncode, 0)
            self.assertNotIn("child started", run.stdout)

    def test_parent_memfd_reused_without_copying(self):
        import fcntl

        shard = self.dir / next(iter(self.weights.values()))
        fd = os.memfd_create("placement-test", os.MFD_ALLOW_SEALING)
        self.addCleanup(os.close, fd)
        os.write(fd, shard.read_bytes())
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS,
                    fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_WRITE)
        shard.unlink()
        shard.symlink_to(f"/proc/{os.getpid()}/fd/{fd}")
        report = self.dir / "placement.json"
        res = self.run_command("--target-layers", "1", "--record", report)
        self.assertEqual(res.returncode, 0, res.stderr)
        data = json.loads(report.read_text())
        self.assertEqual(data["copies"], [])
        self.assertEqual(data["shared"], [shard.name])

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

    def launch(self, *flags: str | Path) -> subprocess.CompletedProcess[str]:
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

    def test_sampler_steps_default_and_overrides(self):
        for flags, count in [((), 25), (("--steps", "16"), 16), (("--steps", "40"), 40)]:
            r = self.launch("--preset", "speed", *flags)
            self.assertEqual(r.returncode, 0, r.stderr)
            cmd = json.loads(r.stdout)["command"]
            self.assertEqual(cmd[cmd.index("--steps") + 1], str(count))
            self.assertEqual(cmd[cmd.index("--") + 2], "{config}")
        r = self.launch("--steps", "config")
        cmd = json.loads(r.stdout)["command"]
        self.assertNotIn("--steps", cmd)
        self.assertEqual(cmd[cmd.index("--") + 2], str((self.a / "manifest.json").resolve()))
        for invalid in ("0", "-1", "1.5", "2147483648"):
            self.assertNotEqual(self.launch("--steps", invalid).returncode, 0)

    def test_profile_controls_steps(self):
        settings = self.dir / "profile.json"
        profile = json.loads((ROOT / "pro6000.json").read_text())
        profile["default_steps"] = 31
        settings.write_text(json.dumps(profile))
        r = self.launch("--settings", settings)
        cmd = json.loads(r.stdout)["command"]
        self.assertEqual(cmd[cmd.index("--steps") + 1], "31")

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

    def test_full_av_uses_same_tela_backend(self):
        plans = []
        for extra in ((), ("--experiment", "av-step2"), ("--experiment", "av-step2-mix")):
            run = self.launch("--preset", "grouped-av", "--placement", "suffix", *extra)
            self.assertEqual(run.returncode, 0, run.stderr)
            plan = json.loads(run.stdout)
            cmd = plan["command"]
            for flag, value in (("--target-layers", "24"), ("--reserve", "5"),
                                ("--touch-dense-seconds", "0.37")):
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            opts = plan["sampler"]
            self.assertEqual(opts["TELA_MAGI2_DENSE_CACHE_MIB"], "2048")
            self.assertEqual(opts["TELA_MAGI2_CACHE_GIB"], "82")
            self.assertEqual(opts["TELA_MAGI2_GROUP_QUANT"], "1")
            self.assertNotIn("TELA_MAGI2_LITECA_HYBRID", opts)
            plans.append(opts)
        full, av, mix = plans
        self.assertNotIn("TELA_MAGI2_LITECA", full)
        for key in ("LITECA", "LITECA_PHASE_IO", "LITECA_STEP_CLOCK", "LITECA_RANK"):
            self.assertEqual(av["TELA_MAGI2_" + key], "1")
        self.assertEqual(full, {k: v for k, v in av.items() if "LITECA" not in k})
        self.assertEqual(mix.pop("TELA_MAGI2_LITECA_AUDIO_MIX"), "0.5")
        self.assertEqual(mix, av)

    def test_speed_preset_expands_to_full_av(self):
        single = self.launch("--preset", "speed", "--placement", "suffix")
        paired = self.launch("--preset", "grouped-av", "--experiment", "av-speed",
                             "--placement", "suffix")
        self.assertEqual(single.returncode, 0, single.stderr)
        self.assertEqual(paired.returncode, 0, paired.stderr)
        plan = json.loads(single.stdout)
        self.assertEqual(plan, json.loads(paired.stdout))
        opts = plan["sampler"]
        self.assertEqual(opts["TELA_MAGI2_LITECA_WARMUP"], "3")
        self.assertEqual(opts["TELA_MAGI2_LITECA_MAX_SKIP"], "2")
        self.assertEqual(opts["TELA_MAGI2_LITECA_TAIL"], "2")
        self.assertEqual(opts["TELA_MAGI2_LITECA_PHASE_IO"], "1")
        self.assertNotIn("TELA_MAGI2_LITECA_REQUIRE_SKIP", opts)
        cmd = plan["command"]
        self.assertEqual(cmd[cmd.index("--target-layers") + 1], "24")
        self.assertFalse(self.out.exists())

    def test_speed_96g_keeps_the_same_sampler_and_host_policy(self):
        flags = ("--placement", "suffix", "--require-skip")
        base = self.launch("--preset", "speed", *flags)
        tuned = self.launch("--preset", "speed-96g", *flags)
        self.assertEqual(base.returncode, 0, base.stderr)
        self.assertEqual(tuned.returncode, 0, tuned.stderr)
        expected = cast(dict[str, object], json.loads(base.stdout))
        sampler = cast(dict[str, str], expected["sampler"])
        self.assertNotIn("TELA_MAGI2_LOOKAHEAD_HEADS", sampler)
        self.assertEqual(sampler["TELA_MAGI2_EXPERT_CHUNK"], "1024")
        sampler.update(TELA_MAGI2_EXPERT_CHUNK="1280", TELA_MAGI2_LOOKAHEAD_HEADS="1")
        self.assertEqual(json.loads(tuned.stdout), expected)

    def test_bundle_overrides_are_validated(self):
        profile = cast(dict[str, object], json.loads((ROOT / "pro6000.json").read_text()))
        bundles = cast(dict[str, dict[str, object]], profile["bundles"])
        path = self.dir / "settings.json"
        invalid_values: tuple[object, ...] = ([], {"EXPERT_CHUNK": "large"}, {"LITECA": 0})
        for bad in invalid_values:
            bundles["speed"]["overrides"] = bad
            _ = path.write_text(json.dumps(profile))
            invalid = self.launch("--settings", path, "--preset", "speed")
            self.assertNotEqual(invalid.returncode, 0)
            self.assertNotIn("Traceback", invalid.stderr)

    def test_speed_preset_rejects_conflicting_overrides(self):
        second = self.launch("--preset", "speed", "--experiment", "hybrid-step2")
        self.assertNotEqual(second.returncode, 0)
        self.assertIn("bundled preset", second.stderr)
        profile = json.loads((ROOT / "pro6000.json").read_text())
        path = self.dir / "settings.json"
        profile["bundles"]["speed"]["experiment"] = ""
        _ = path.write_text(json.dumps(profile))
        invalid = self.launch("--settings", path, "--preset", "speed")
        self.assertNotEqual(invalid.returncode, 0)
        self.assertIn("specify an experiment", invalid.stderr)
        del profile["bundles"]
        _ = path.write_text(json.dumps(profile))
        old = self.launch("--settings", path, "--preset", "grouped")
        self.assertEqual(old.returncode, 0, old.stderr)
        self.assertNotIn("TELA_MAGI2_LITECA", json.loads(old.stdout)["sampler"])

    def test_invalid_av_settings_rejected(self):
        profile = json.loads((ROOT / "pro6000.json").read_text())
        settings = self.dir / "profile.json"
        for bad in ({"LITECA_STEP_CLOCK": 1}, {"LITECA": 1, "LITECA_PHASE_IO": 1, "LITECA_RANK": 2},
                    {"LITECA": 1, "LITECA_PHASE_IO": 1, "LITECA_HYBRID": 1, "LITECA_RANK": 1}):
            profile["experimental"]["invalid"] = bad
            settings.write_text(json.dumps(profile))
            self.assertNotEqual(self.launch("--settings", settings, "--experiment", "invalid").returncode, 0)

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


class BridgeSteps(TemporaryCase):
    def test_sampler_config_and_resume_identity(self):
        if TYPE_CHECKING or __package__:
            from . import bridge
        else:
            import bridge

        cfg = self.dir / "model.json"
        cfg.write_text('{"evaluation_config":{"num_inference_steps":16}}')
        index = self.dir / "index.json"
        index.write_text('{"weight_map":{"x":"model.json"}}')
        work = self.dir / "job"
        argv = ["bridge.py", "run", "--upstream", ".", "--checkpoint-root", ".",
                "--config", str(cfg), "--native-bin", sys.executable, "--index", str(index),
                "--workdir", str(work), "--prompt", "test", "--output", str(self.dir / "out.mp4")]
        seen = []

        def execute(command, **kwargs):
            if command[2] == "prepare":
                Path(command[command.index("--tensors") + 1]).touch()
                Path(command[command.index("--manifest") + 1]).write_text(
                    '{"grid":[1,1,1],"video_rows":1,"audio_rows":1,"locked_video_rows":0,"valid_rows":2}'
                )
            elif "--sample" in command:
                seen.append(json.loads(Path(command[1]).read_text())["evaluation_config"]["num_inference_steps"])
                raise InterruptedError
            else:
                self.fail(command)

        with patch.object(bridge.shutil, "which", return_value=None), patch.object(bridge.subprocess, "run", execute):
            with patch.object(sys, "argv", argv), self.assertRaises(InterruptedError):
                bridge.main()
            with patch.object(sys, "argv", argv + ["--resume", "--steps", "40"]):
                with self.assertRaisesRegex(ValueError, "resume parameters"):
                    bridge.main()
            with patch.object(sys, "argv", argv + ["--resume", "--steps", "25"]), self.assertRaises(InterruptedError):
                bridge.main()
        self.assertEqual(seen, [25, 25])
        self.assertEqual(json.loads(cfg.read_text())["evaluation_config"]["num_inference_steps"], 16)


if __name__ == "__main__":
    unittest.main()
