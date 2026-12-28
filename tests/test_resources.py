import sys
import tempfile
import unittest

from wikitron.resources import CommandError, ResourceLimits, run_command


class ResourceTests(unittest.TestCase):
    def test_resource_validation(self):
        ResourceLimits().validate()
        for values in (
            {"threads": 0},
            {"context_size": 0},
            {"batch_size": 0},
            {"ubatch_size": 0},
            {"ubatch_size": 600},
            {"batch_size": 600},
            {"gpu_layers": -1},
            {"timeout_seconds": 0},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                ResourceLimits(**values).validate()
        limits = ResourceLimits.from_dict({"threads": 2})
        self.assertEqual(limits.threads, 2)

    def test_run_command_success_input_env_and_cwd(self):
        with tempfile.TemporaryDirectory() as directory:
            completed = run_command(
                [sys.executable, "-c", "import os,sys; print(os.environ['TEST_VALUE']); print(sys.stdin.read()); print(os.getcwd())"],
                timeout_seconds=5,
                input_text="hello",
                env={"TEST_VALUE": "yes"},
                cwd=directory,
            )
            self.assertEqual(completed.returncode, 0)
            self.assertIn("yes\nhello", completed.stdout)
            self.assertIn(directory, completed.stdout)

    def test_run_command_errors(self):
        with self.assertRaises(ValueError):
            run_command([], timeout_seconds=1)
        with self.assertRaises(CommandError):
            run_command([sys.executable, "-c", "import sys; sys.stderr.write('bad'); sys.exit(2)"], timeout_seconds=5)
        with self.assertRaises(CommandError):
            run_command([sys.executable, "-c", "import time; time.sleep(1)"], timeout_seconds=0.01)
        with self.assertRaises(CommandError):
            run_command(["/definitely/not/a/real/command"], timeout_seconds=1)


if __name__ == "__main__":
    unittest.main()
