import json
import tempfile
import unittest
from pathlib import Path

from wikitron.config import (
    ClientConfig,
    DatasetConfig,
    RetrieverConfig,
    RagConfig,
    Settings,
    TrainingConfig,
    load_config,
)
from wikitron.resources import ResourceLimits


class ConfigTests(unittest.TestCase):
    def test_defaults_validate(self):
        Settings().validate()

    def test_load_json_and_toml(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            json_path = root / "config.json"
            json_path.write_text(json.dumps({"datasets": {"base_prompt_set_size": 2}}))
            self.assertEqual(load_config(json_path).datasets.base_prompt_set_size, 2)
            toml_path = root / "config.toml"
            toml_path.write_text("[datasets]\nbase_prompt_set_size = 3\n")
            self.assertEqual(load_config(toml_path).datasets.base_prompt_set_size, 3)

    def test_client_and_retriever_validation(self):
        with self.assertRaises(ValueError):
            ClientConfig(max_tokens=0).validate()
        with self.assertRaises(ValueError):
            ClientConfig(temperature=3).validate()
        with self.assertRaises(ValueError):
            RetrieverConfig(url="").validate()
        with self.assertRaises(ValueError):
            RetrieverConfig(timeout_seconds=0).validate()
        self.assertEqual(ClientConfig.from_dict({"model": "other"}).model, "other")
        self.assertEqual(RetrieverConfig.from_dict({"timeout_seconds": 2}).timeout_seconds, 2)

    def test_dataset_conversion_and_validation(self):
        config = DatasetConfig.from_dict({"topics": ["one", "two"]})
        self.assertEqual(config.topics, ("one", "two"))
        with self.assertRaises(ValueError):
            DatasetConfig.from_dict({"topics": "one"})
        with self.assertRaises(ValueError):
            DatasetConfig(base_prompt_set_size=0).validate()
        with self.assertRaises(ValueError):
            DatasetConfig(topics=()).validate()

    def test_rag_concurrency_validation(self):
        config = RagConfig.from_dict({"concurrent_requests": 4})
        config.validate()
        self.assertEqual(config.concurrent_requests, 4)
        for value in (0, -1, "2", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RagConfig(concurrent_requests=value).validate()

    def test_rag_chunk_size_defaults_and_validation(self):
        self.assertEqual(RagConfig().chunk_size, 262144)
        self.assertEqual(RagConfig.from_dict({"chunk_size": 8192}).chunk_size, 8192)
        for value in (0, -1, "256k", True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                RagConfig(chunk_size=value).validate()

    def test_training_resources_and_validation(self):
        config = TrainingConfig.from_dict(
            {"resources": {"threads": 2, "context_size": 128, "batch_size": 64, "ubatch_size": 32}}
        )
        self.assertEqual(config.resources.threads, 2)
        config.validate()
        for values in (
            {"rank": 0},
            {"epochs": 0},
            {"optimizer": "bad"},
            {"reasoning": "bad"},
            {"validation_split": 1},
            {"flash_attention": "bad"},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                TrainingConfig(**values).validate()

    def test_null_optional_clients_are_accepted(self):
        settings = Settings.from_dict({
            "capabilities": {"baseline": None, "candidate": None},
            "main_training": {"baseline": None, "candidate": None},
        })
        self.assertIsNone(settings.capabilities.baseline)
        self.assertIsNone(settings.main_training.candidate)

    def test_unknown_settings_are_rejected(self):
        with self.assertRaises(ValueError):
            ClientConfig.from_dict({"unknown": 1})
        with self.assertRaises(ValueError):
            Settings.from_dict({"unknown": {}})
        with self.assertRaises(ValueError):
            ResourceLimits.from_dict({"unknown": 1})


if __name__ == "__main__":
    unittest.main()
