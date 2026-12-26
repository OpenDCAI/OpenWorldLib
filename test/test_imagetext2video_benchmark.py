"""Offline regression tests for the image-text-to-video benchmark."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from data.benchmarks.benchmark_loader import BenchmarkLoader
from data.benchmarks.tasks_map import tasks_map


class ImageTextToVideoBenchmarkTest(unittest.TestCase):
    def test_load_mixed_inputs(self):
        info = tasks_map["imagetext2video_gen"]["it2vgen_test"]
        entries = [
            {"id": "image", "generation_text": "Pan left", "ref_image": "images/frame.png"},
            {"id": "text", "generation_text": "Waves roll in"},
        ]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "metadata.jsonl").write_text(
                "".join(json.dumps(entry) + "\n" for entry in entries), encoding="utf-8"
            )
            image, text = BenchmarkLoader().load_benchmark(
                "imagetext2video_gen", "it2vgen_test", data_path=root, data_info=info
            )
            self.assertEqual(image["ref_image"], str((root / "images/frame.png").resolve()))
            self.assertEqual(text, entries[1])

        self.assertEqual(info["output_keys"], ["generated_video"])
        for sample in (image, text):
            prompt = info["eval_prompt"](sample)
            self.assertIn(sample["generation_text"], prompt)
            self.assertIn("[Text-Video Alignment Score]", prompt)
            self.assertIn("[Overall Score]", prompt)

    def test_missing_generation_text(self):
        info = tasks_map["imagetext2video_gen"]["it2vgen_test"]
        with TemporaryDirectory() as directory:
            (Path(directory) / "metadata.jsonl").write_text(
                '{"ref_image": "frame.png"}\n', encoding="utf-8"
            )
            with self.assertRaisesRegex(KeyError, "generation_text"):
                BenchmarkLoader().load_benchmark(
                    "imagetext2video_gen", "it2vgen_test", data_path=directory, data_info=info
                )
