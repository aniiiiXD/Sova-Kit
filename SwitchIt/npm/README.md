# switchit-skill

An installer for the **$switchit** companion agent skill. The skill guides trace discovery, workflow reconstruction, fixed-check evaluation, and reviewed workflow export.

The installer only copies its bundled `SKILL.md`. It does not install Python, the SwitchIt library, npm dependencies, or native agent integrations.

## Install

Install or refresh the companion skill and the separately installed library:

```sh
python3 -m pip install /path/to/SwitchIt
npx switchit-skill@latest
```

From this checkout:

```sh
node npm/bin/install.js
node npm/bin/install.js --dest /tmp/switchit-skill-check
```

The default destination is `~/.agents/skills/switchit`. `--dest DIRECTORY` installs `SKILL.md` directly inside that exact directory, allowing isolated installation tests. Repeating an installation with identical content is a no-op; updates replace the skill atomically.

After installing this package, use `switchit-skill` with the same arguments. Invoke `$switchit` in an agent that supports skills from the chosen location. The installer does not configure an agent's search paths.

## The library

The skill drives SwitchIt's Python library, `switchit.api`, which is installed separately, for example from a local checkout:

```sh
python3 -m pip install /path/to/SwitchIt
python3 -c "from switchit import api; print(api.run_pipeline(demo=True, state_dir='/tmp/switchit-demo')['report']['html'])"
```

SwitchIt has no command line; the skill tells the agent which `switchit.api` functions to call. The functions it names depend on the library version, not this installer version.

## Development

```sh
npm --prefix npm test
npm --prefix npm pack --ignore-scripts
```

The canonical source is `skills/switchit/SKILL.md` at the repository root. Its copy in this package must match before distribution. Tests cover explicit destinations, repeat installs, error handling, and package contents.

Repository: [aniiiiXD/SwitchIt](https://github.com/aniiiiXD/SwitchIt)

MIT license.
