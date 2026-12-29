"""Check slicing and error handling without a model or GPU."""

import unittest

import numpy as np

from .compare_latents import compare


class Latents(unittest.TestCase):
    @staticmethod
    def sample():
        meta = dict(grid=[2, 1, 1], video_rows=2, audio_rows=1, locked_video_rows=1,
                    valid_rows=4, rows=5, channels=48)
        base = np.ones((5, 64), dtype=np.float32)
        return meta, base, base.copy()

    def test_video_audio_separate(self):
        meta, base, new = self.sample()
        new[1, :48] = 2
        result = compare(meta, base, new)
        assert result["video"] is not None and result["audio"] is not None
        self.assertEqual(result["video"]["relative_L2"], 1.0)
        self.assertEqual(result["audio"]["changed"], 0)
        new[2, 63] = 0
        audio = compare(meta, base, new)["audio"]
        assert audio is not None
        self.assertEqual(audio["relative_L2"], 0.125)

    def test_excluded_regions_report_changes(self):
        meta, base, new = self.sample()
        new[0, 0] = 0
        new[1, 48] = 0
        new[3:, 0] = 0
        result = compare(meta, base, new)
        for delta in (result["video"], result["audio"]):
            assert delta is not None
            self.assertEqual(delta["changed"], 0)
        self.assertFalse(result["locked_same"])
        self.assertFalse(result["remaining_rows_same"])
        self.assertFalse(result["video_padding_same"])

    def test_empty_and_zero_norm(self):
        meta, base, new = self.sample()
        base.fill(0)
        result = compare(dict(meta, audio_rows=0), base, new)
        self.assertIsNone(result["audio"])
        assert result["video"] is not None
        self.assertIsNone(result["video"]["relative_L2"])
        self.assertIsNone(result["video"]["cosine"])

    def test_invalid_input(self):
        meta, base, new = self.sample()
        for bad in (new[1:], new.astype(np.float16), new * np.nan):
            with self.assertRaises(ValueError):
                compare(meta, base, bad)
        with self.assertRaises(ValueError):
            compare(dict(meta, valid_rows=2), base, new)


if __name__ == "__main__":
    unittest.main()
