"""Exercise the converter without dataset downloads or a model."""

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from eval_datasets import convert_eval_datasets_to_jsonl as converter


class DatasetLimitTests(unittest.TestCase):
    def test_read_only_requested_rows(self):
        spec = converter.require_dataset_spec("HuggingFaceH4/mt_bench_prompts")
        prompts = [["first", "follow-up"], ["second"]]
        for limit, expected in ((1, 1), (2, 2), (3, 2), (None, 2)):
            with self.subTest(limit=limit), tempfile.TemporaryDirectory() as tmp:
                args = Namespace(output_path=Path(tmp) / "sample.jsonl", max_rows=limit)
                rows = ({"prompt": turns} for turns in prompts)
                with patch.object(converter, "iter_dataset_rows", return_value=rows):
                    path, count = converter.convert_dataset(spec, args)

                self.assertEqual(count, expected)
                lines = path.read_text(encoding="utf-8").splitlines()
                self.assertEqual([json.loads(line)["turns"] for line in lines], prompts[:expected])
                self.assertEqual([row["prompt"] for row in rows], prompts[expected:])

    def test_limit_at_shard_boundary(self):
        spec = converter.require_dataset_spec("livecodebench/code_generation_lite")
        with tempfile.TemporaryDirectory() as tmp:
            shard = Path(tmp) / "test.jsonl"
            shard.write_text('{"messages":[{"role":"user","content":"hello"}]}\n', encoding="utf-8")
            args = Namespace(
                output_path=Path(tmp) / "sample.jsonl", max_rows=1, split=None, config_name=None
            )
            hub = ModuleType("huggingface_hub")
            hub.hf_hub_download = Mock(return_value=shard)
            with patch.dict(sys.modules, {"huggingface_hub": hub}):
                path, count = converter.convert_dataset(spec, args)

            self.assertEqual(count, 1)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"turns": ["hello"]})
            hub.hf_hub_download.assert_called_once_with(
                spec.hf_name, filename=spec.jsonl_files[0], repo_type="dataset"
            )
