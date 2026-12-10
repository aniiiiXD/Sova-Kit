"""Guard extraction boundaries and legacy imports without duplicating algorithms."""

import ast
import importlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch



class ModuleBoundaryTests(unittest.TestCase):
    def test_focused_modules_do_not_load_legacy_facades_or_execution(self):
        # Fresh interpreters reveal accidental eager imports hidden by test order.
        for module in (
            "importers.layouts", "importers.codex", "importers.claude_code",
            "hierarchy", "workflow_discovery", "evaluation",
        ):
            with self.subTest(module=module):
                completed = subprocess.run(
                    [sys.executable, "-c",
                     "import importlib, json, sys; "
                     "importlib.import_module(sys.argv[1]); "
                     "print(json.dumps(sorted(sys.modules)))",
                     f"switchit.{module}"],
                    cwd=Path(__file__).resolve().parents[1],
                    capture_output=True, text=True, check=True,
                )
                loaded = set(json.loads(completed.stdout))
                self.assertFalse(loaded.intersection({
                    "switchit.core", "switchit.runner",
                    "switchit.api", "switchit.providers",
                    "switchit.replay", "switchit.reporting",
                }))


if __name__ == "__main__":
    unittest.main()
