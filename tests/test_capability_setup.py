import importlib.util
import io
import sqlite3
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from wikitron.capabilities import CapabilityStore


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "setup-capabilities.py"
SPEC = importlib.util.spec_from_file_location("setup_capabilities", SCRIPT)
setup = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(setup)


class CapabilitySetupTests(unittest.TestCase):
    def test_setup_is_idempotent_and_reset_clears_capability_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.toml"
            database = root / "results.sqlite3"
            arguments = [
                "--config",
                str(config),
                "--database",
                str(database),
                "--count",
                "2",
                "--baseline-model",
                "original",
                "--candidate-model",
                "trained",
            ]
            with redirect_stdout(io.StringIO()):
                self.assertEqual(setup.main(arguments), 0)
            first_config = config.read_text(encoding="utf-8")
            self.assertIn("[capabilities.candidate]", first_config)
            self.assertIn("model = \"trained\"", first_config)
            self.assertIn("[verifier]", first_config)
            with CapabilityStore(database) as store:
                run_id = store.start_run(
                    capabilities="test-capability-a",
                    baseline_model="original",
                    candidate_model="trained",
                    validator_model="validator",
                    total=1,
                )
                example = {"prompt": "p", "answer": "a", "ability": "test-capability-a"}
                verdict = {
                    "baseline": {"rating": 65, "reason": "ok"},
                    "candidate": {"rating": 61, "reason": "ok"},
                }
                store.add_result(run_id, 0, example, "base", "candidate", verdict)
                store.finish_run(run_id, "completed", True)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(setup.main(arguments), 0)
            self.assertEqual(config.read_text(encoding="utf-8"), first_config)
            with sqlite3.connect(database) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM capability_runs").fetchone()[0], 1)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(setup.main([*arguments, "--reset-db"]), 0)
            with sqlite3.connect(database) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM capability_runs").fetchone()[0], 0)
                self.assertEqual(connection.execute("SELECT count(*) FROM capability_results").fetchone()[0], 0)


if __name__ == "__main__":
    unittest.main()
