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
                    "switchit.cli", "switchit.mcp_server", "switchit.providers",
                    "switchit.replay", "switchit.reporting",
                }))

    def test_implementations_do_not_depend_on_compatibility_facades(self):
        package = Path(__file__).resolve().parents[1] / "switchit"
        forbidden = {"core", "runner"}
        for path in package.rglob("*.py"):
            if path.stem in forbidden or path.name == "__init__.py":
                continue
            with self.subTest(module=path.relative_to(package)):
                for node in ast.walk(ast.parse(path.read_text())):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotIn(alias.name, {f"switchit.{n}" for n in forbidden})
                    elif isinstance(node, ast.ImportFrom):
                        self.assertNotIn(node.module, {f"switchit.{n}" for n in forbidden})
                        if node.module == "switchit" or (node.level and node.module is None):
                            self.assertTrue(forbidden.isdisjoint(a.name for a in node.names))

    def test_legacy_function_imports_resolve_to_owning_modules(self):
        for facade, owner, name in (
            ("core", "normalization", "make_call"),
            ("core", "hierarchy", "build_traces"),
            ("core", "workflow_discovery", "group_workflows"),
            ("core", "cases", "select_cases"),
            ("runner", "evaluation", "evaluate_check"),
            ("runner", "replay", "run_replay"),
            ("runner", "reporting", "write_report"),
        ):
            with self.subTest(name=name):
                old = importlib.import_module(f"switchit.{facade}")
                new = importlib.import_module(f"switchit.{owner}")
                self.assertIs(getattr(old, name), getattr(new, name))


if __name__ == "__main__":
    unittest.main()
