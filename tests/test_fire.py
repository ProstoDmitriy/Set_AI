"""Тесты детектора спектральных кандидатов без PyTorch."""

import io
import unittest

import numpy as np

from src.fire import demo_data, detect_fire, false_color, load_npz, overlay


class TestFire(unittest.TestCase):
    def test_hot_target(self):
        a, b, c, _ = demo_data()
        result = detect_fire(a, b, c)
        self.assertEqual(result.status, "candidate")
        self.assertEqual(result.candidate_pixels, 216)
        self.assertEqual(result.components, 1)
        self.assertFalse(result.event("demo", synthetic=True)["confirmed_fire"])
        self.assertEqual(overlay(false_color(a, b, c), result).size, (128, 128))

    def test_normal_land(self):
        a = np.full((8, 8), 0.1)
        self.assertEqual(detect_fire(a, a, a).status, "no_candidate")

    def test_no_data(self):
        a = np.zeros((8, 8))
        r = detect_fire(a, a, a)
        self.assertEqual(r.status, "unknown")
        self.assertTrue(np.all(r.mask == 255))

    def test_cloud_quality_mask(self):
        a, b, c, _ = demo_data()
        valid = np.ones(a.shape, dtype=bool)
        valid[50:58, 60:87] = False
        self.assertEqual(detect_fire(a, b, c, valid).status, "no_candidate")

    def test_invalid_dn(self):
        a = np.full((8, 8), 2000)
        with self.assertRaises(ValueError):
            detect_fire(a, a, a)

    def test_isolated_pixel(self):
        a = np.full((8, 8), 0.1)
        b = a.copy()
        c = a.copy()
        a[4, 4], c[4, 4] = 0.6, 0.05
        self.assertEqual(detect_fire(a, b, c).candidate_pixels, 0)

    def test_npz_roundtrip(self):
        a, b, c, _ = demo_data()
        buffer = io.BytesIO()
        np.savez_compressed(buffer, b12=a, b11=b, b8a=c)
        self.assertEqual(
            detect_fire(*load_npz(buffer.getvalue())).candidate_pixels, 216
        )

    def test_bad_shape(self):
        a = np.ones((8, 8))
        with self.assertRaises(ValueError):
            detect_fire(a, a, np.ones((4, 4)))


if __name__ == "__main__":
    unittest.main()
