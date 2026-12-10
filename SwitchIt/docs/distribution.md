# Distribution surfaces

SwitchIt is one Python library with one entry point, `switchit.api`. It has no command line: coding agents call the functions, and a UI can later sit on the same functions. The Node launcher that used to run `python -m switchit.cli` (`harness-js/`) was removed with the command line; see [api-migration.md](api-migration.md).

| Artifact | Source | Responsibility | Runtime requirements |
| --- | --- | --- | --- |
| Python library | `pyproject.toml`, `switchit/` | Import, trajectories, replay, evaluation, routing and training plans, through `switchit.api` | Python 3.10+; optional extras for selected providers/formats |
| Agent skills | `skills/switchit`, `skills/pellet`, `skills/perch` | Tell a coding agent which `switchit.api` functions to call, and the safety rules around them | A compatible host agent and the library |
| Companion skill installer | `npm/` (`switchit-skill`), `scripts/install-skill.sh` | Copy a bundled skill into a supported agent's skill directory | Node 18+ (npm) or a POSIX shell; library installed separately |

## Skill synchronization and isolated installation

The canonical skills must match their packaged copies byte-for-byte (checked by `tests/test_packaging.py`):

```text
skills/switchit/SKILL.md   npm/skills/switchit/SKILL.md
skills/pellet/SKILL.md     npm/skills/pellet/SKILL.md
skills/perch/SKILL.md      npm/skills/perch/SKILL.md
```

The source and npm installers support explicit destinations. The destination is the exact directory containing `SKILL.md`, not a parent to which another `switchit` component is appended:

```sh
./scripts/install-skill.sh --dest /tmp/switchit-shell-skill
node npm/bin/install.js --dest /tmp/switchit-node-skill
```

Without `--dest`, both retain the existing default `~/.agents/skills/switchit`. Repeated installs with identical content are no-ops. Updates use a temporary file and atomic replacement. Installers do not modify an agent's configuration or install the library.

## The library calls in the companion skill

The synchronized skill documents these calls:

```python
from switchit import api

api.import_sessions(agents={"codex": "~/.codex/sessions"}, state_dir=".switchit")
api.build_trajectories(state_dir=".switchit")
api.run_pipeline(demo=True, state_dir="/tmp/switchit-demo")
```

Replay uses recorded fixtures by default. A live target needs `remote=True`, and the function's docstring says what it sends. The skill reuses existing session authorization rather than asking for it again, while respecting explicit no-push/no-publish instructions.

## Verification and release inputs

```sh
npm --prefix npm test
python3 -m unittest tests.test_packaging tests.test_api
```

Tests use temporary skill destinations. They verify installer idempotency and errors, synchronized skill copies, `npm pack` contents, and the public API surface. Packaging runs offline with scripts disabled and writes tarballs to temporary directories. The skill installer tarball contains its installer, skills, and metadata only.

Before a real release, the release controller must additionally verify the installed library, version metadata consistency, and the intended publication destinations. Package names and local source metadata are not proof of publication. Changes here are prepared locally; these instructions do not perform or authorize a release.
