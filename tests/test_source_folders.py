import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from qwen4.source_folders import folders, resolve_source, suite_choices, MANUAL, PREFIX


class SourceFolders(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.models = Path(tmp.name)
        self.root = self.models / "LLM"
        self.folder = self.root / "org" / "model"
        self.folder.mkdir(parents=True)
        (self.folder / "config.json").write_text(json.dumps({"model_type":"qwen4_moe"}))
        (self.folder / "model.safetensors.index.json").write_text("{}")

    def test_suite(self):
        self.assertEqual(suite_choices(self.models, ["[LLM] model-00001-of-00020.safetensors", "ok.safetensors"]),
                         ["ok.safetensors", PREFIX+"org/model"])
        self.assertEqual(resolve_source(self.models, "old", "org/model"), "org/model")
        self.assertEqual(resolve_source(self.models, "/custom", MANUAL), "/custom")
        with self.assertRaises(ValueError):
            resolve_source(self.models, "", "../outside")

    def test_filter(self):
        for data in ('{}', '{', '{"model_type":"qwen4_moe","quantization_config":{"bits":4}}'):
            (self.folder / "config.json").write_text(data)
            self.assertEqual(folders(self.models), [])

    def test_nodes(self):
        fake = SimpleNamespace(models_dir=self.models)
        with patch.dict(sys.modules, {"folder_paths":fake,
                "qwen4.loader_node":SimpleNamespace(LLM_PREFIX="[LLM] ", model_names=lambda _:[], checkpoint_path=None),
                "qwen4.benchmark_node":SimpleNamespace(Qwen4Benchmark=None, DEFAULT_PROMPT="")}):
            from qwen4 import performance_nodes as p
            for node in (p.Qwen4BuildAndBenchmark,p.Qwen4MixedPrecisionConverter,p.Qwen4W3A8Converter):
                self.assertIn("org/model", node.INPUT_TYPES()["optional"]["source_folder"][0])
            choices = p.Qwen4PerformanceSuite.INPUT_TYPES()["required"]["clip_name"][0]
            self.assertEqual(choices, [PREFIX+"org/model"])
            with patch.object(p.Qwen4BuildAndBenchmark, "run", return_value={"ui":{}, "result":("model","path","json")}) as run:
                self.assertEqual(p.Qwen4PerformanceSuite().run(choices[0])["result"], ("path","json"))
                run.assert_called_once_with("",source_folder="org/model")
