"""Benchmark used by scripts/test_benchmark/imagetext2video_eval.sh.

Provide metadata.jsonl under --data_path, with one sample per line, e.g.
{"id": "001", "generation_text": "Pan left", "ref_image": "images/frame.png"}

Only generation_text is required. BenchmarkLoader resolves optional ref_image
paths relative to the dataset root and preserves other fields such as fps.
"""

from ..text2video_generation.benchmark_mapping import eval_prompt


info = {
    "input_keys": ["generation_text"],
    "output_keys": ["generated_video"],
    "metadata_path": "metadata.jsonl",
    "eval_prompt": eval_prompt,
}

benchmarks = {
    "it2vgen_test": info,
}
