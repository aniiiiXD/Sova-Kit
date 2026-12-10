"""Render docs/api-reference.md from switchit.api's docstrings, so the reference cannot drift from the code.

tests/test_api.py checks the file matches. To rewrite it after changing a docstring or signature:

    python3 -c "import sys; sys.path[:0] = ['.', 'tests']; import api_reference; api_reference.write()"
"""

import inspect
import re
from pathlib import Path

from switchit import api

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "docs" / "api-reference.md"

INTRO = """# API reference

Generated from the docstrings in [switchit/api.py](../switchit/api.py); `tests/test_api.py` checks it is current.
How the old commands map to these functions: [api-migration.md](api-migration.md).

```python
from switchit import api
```
"""


def _sections() -> list:
    """(first line, title) of each numbered section comment in api.py."""
    lines = Path(api.__file__).read_text(encoding="utf-8").splitlines()
    return [(number + 1, match.group(1)) for number, line in enumerate(lines)
            if (match := re.match(r"# \d+\. (.+)$", line))]


def _signature(name, value) -> str:
    target = value.__init__ if inspect.isclass(value) and name != "Relay" else value
    if inspect.isclass(value):
        return f"class {name}"
    text = str(inspect.signature(target))
    text = re.sub(r"'([A-Za-z_][\w\[\], .]*)'", r"\1", text)  # string annotations (from __future__) unquoted
    return f"{name}{text}"


def _doc(value) -> str:
    return inspect.cleandoc(value.__doc__ or "")


def render() -> str:
    module_doc = inspect.cleandoc(api.__doc__)
    rules = module_doc[module_doc.index("Rules every function keeps:"):]
    out = [INTRO, "## " + rules.splitlines()[0].rstrip(":"), "", "\n".join(rules.splitlines()[1:]).strip(), ""]
    errors = [name for name in api.__all__ if inspect.isclass(getattr(api, name))
              and issubclass(getattr(api, name), BaseException)]
    out += ["## Errors", ""]
    for name in errors:
        value = getattr(api, name)
        bases = ", ".join(base.__name__ for base in value.__bases__)
        out += [f"### `{name}({bases})`", "", _doc(value), ""]
    sections = _sections()
    grouped = {title: [] for _, title in sections}
    for name in api.__all__:
        value = getattr(api, name)
        if name in errors:
            continue
        line = inspect.getsourcelines(value)[1]
        title = [title for start, title in sections if start <= line][-1]
        grouped[title].append((line, name, value))
    for _, title in sections:
        out += [f"## {title}", ""]
        for _, name, value in sorted(grouped[title], key=lambda item: item[0]):
            out += [f"### `{name}`", "", "```python", _signature(name, value), "```", "", _doc(value), ""]
            if inspect.isclass(value):
                for member, attribute in vars(value).items():
                    if member.startswith("_") or not (attribute.__doc__ or "").strip():
                        continue
                    kind = "property" if isinstance(attribute, property) else "method"
                    shown = f"{member}{inspect.signature(attribute)}" if kind == "method" else member
                    out += [f"- `{shown}`: {_doc(attribute)}"]
                out += [""]
    return "\n".join(out).rstrip() + "\n"


def write() -> None:
    REFERENCE.write_text(render(), encoding="utf-8")
