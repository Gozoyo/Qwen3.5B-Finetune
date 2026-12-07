"""Unit and integrity tests for Grounded Qwen3.5-9B geometry, parsing, leakage guards, and OOD transforms.

AI Attribution: Unit tests written to verify deterministic preprocessing, coordinate mapping,
and non-overlapping corruption invariants locally without requiring GPU weights.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from diag_baseline import parse_point_norm1000, parse_yes_no, strip_thinking  # noqa: E402
from eval_ood import degrade_blur_jpeg, degrade_distractor_occlusion, degrade_low_contrast  # noqa: E402
from zoom_pipeline import compute_crop_box, parse_bbox_or_point_norm1000  # noqa: E402


class PipelineUnitTests(unittest.TestCase):
    def test_strip_thinking_and_parse_yes_no(self) -> None:
        raw = "<think>Let me look closely at the chart...</think>No, the left bar is taller."
        cleaned = strip_thinking(raw)
        self.assertTrue(cleaned.startswith("No"))
        self.assertEqual(parse_yes_no(cleaned), "0")
        self.assertEqual(parse_yes_no("Yes, both lines match."), "1")

    def test_point_and_bbox_norm1000_mapping(self) -> None:
        px = parse_point_norm1000('{"point": [500, 250]}', 2000, 1000)
        self.assertEqual(px, (1000.0, 250.0))
        box, ctr = parse_bbox_or_point_norm1000('{"bbox": [100, 200, 300, 400]}', 1000, 1000)
        self.assertEqual(box, (100, 200, 300, 400))
        self.assertEqual(ctr, (200.0, 300.0))

    def test_compute_crop_box_clamping(self) -> None:
        cb = compute_crop_box(2560, 1440, (2550.0, 1430.0), crop_fraction=0.40, min_crop_px=384)
        self.assertGreaterEqual(cb[0], 0)
        self.assertGreaterEqual(cb[1], 0)
        self.assertLessEqual(cb[2], 2560)
        self.assertLessEqual(cb[3], 1440)
        self.assertLess(cb[0], cb[2])
        self.assertLess(cb[1], cb[3])

    def test_ood_degradations_preserve_gt_region(self) -> None:
        img = Image.new("RGB", (640, 480), color=(210, 210, 210))
        gt = [300, 220, 340, 250]
        occ = degrade_distractor_occlusion(img, gt, seed=42)
        # Ground truth target patch must remain unoccluded (210, 210, 210)
        self.assertEqual(occ.getpixel((320, 235)), (210, 210, 210))
        self.assertEqual(degrade_blur_jpeg(img).size, (640, 480))
        self.assertEqual(degrade_low_contrast(img).size, (640, 480))

    def test_leakage_guard_keywords_present(self) -> None:
        train_v2 = (ROOT / "src" / "train_sft_ui_v2.py").read_text(encoding="utf-8")
        for banned_app in ("premiere", "quartus", "solidworks", "stata", "blender", "davinci", "photoshop", "powerpoint"):
            self.assertIn(banned_app, train_v2)

    def test_swapped_bbox_and_malformed_outputs(self) -> None:
        box, ctr = parse_bbox_or_point_norm1000("[400, 800, 200, 600]", 1000, 500)
        self.assertEqual(box, (200, 300, 400, 400))
        self.assertEqual(ctr, (300.0, 350.0))
        self.assertIsNone(parse_point_norm1000("No UI target visible", 1920, 1080))
        self.assertIsNone(parse_yes_no("maybe unclear"))

    def test_crop_box_fallback_without_point(self) -> None:
        cb = compute_crop_box(1920, 1080, None, None, crop_fraction=0.50, min_crop_px=384)
        self.assertEqual(cb, (480, 270, 1440, 810))


if __name__ == "__main__":
    unittest.main()
