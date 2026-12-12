# Versioning

How this package numbers its releases and records what changed, so a package that depends on it can pin a version
and know what it gets. The same convention (`versioning/1`, Zach 2026-12-12) runs in every package made from
[package_template](https://github.com/zacharyyamaoka/package_template).

```mermaid
flowchart LR
  change([A change to the code]) --> fragment["changes/&lt;slug&gt;.&lt;type&gt;.md<br/>one per change"]
  fragment --> check{{"tools/check_changes.py<br/>CI: code changed, no fragment = red"}}
  fragment --> release["tools/release.py<br/>highest type = the bump<br/>griffe: API broke without 'breaking' = refused"]
  release --> version["pyproject version<br/>X.Y.Z"]
  release --> changelog["CHANGELOG.md<br/>## X.Y.Z — date"]
  release --> tag["git tag vX.Y.Z<br/>(pushed only with --push)"]
```

## The version

`[project].version` in pyproject.toml, static, `MAJOR.MINOR.PATCH` ([SemVer 2.0](https://semver.org)), is the one
truth. Never `dynamic`, never edited by hand: `tools/release.py` sets it. The version is what a dependent pins; its
`uv.lock` records the exact commit.

## Change fragments

Every change adds one file, `changes/<slug>.<type>.md`, in the same commit: a sentence or two for someone who uses
this package (a migration note for `breaking`). `changes/README.md` shows how. Its type sets the bump:

| type | CHANGELOG section | bump from 1.0 | bump while 0.x |
|---|---|---|---|
| `breaking`   | Breaking    | major | minor |
| `added`      | Added       | minor | patch |
| `changed`    | Changed     | minor | patch |
| `deprecated` | Deprecated  | minor | patch |
| `fixed`      | Fixed       | patch | patch |
| `trivial`    | (not shown) | none  | none  |

A release bumps by the highest type waiting. Removing or renaming public API is always `breaking`. Before 1.0 the
minor is the compatibility line, so every bump moves down one step.

## A release

```bash
python3 tools/release.py --dry-run
```

prints the next version, the fragments, the API check and the CHANGELOG section it would write. Without
`--dry-run` it sets pyproject's version, runs `towncrier build` (fragments into a new CHANGELOG.md section, then
deleted), commits `Release X.Y.Z` and tags `vX.Y.Z`. It refuses when [griffe](https://mkdocstrings.github.io/griffe/)
finds the public Python API broken since the last tag and no `breaking` fragment says so (and runs
`tools/contract.py diff` too, where a package has one). `--push` pushes main and the tag; it is opt-in because a tag
can publish to PyPI and a release is the owner's call.

## Depending on another of our packages

Declare a range in `[project].dependencies`, under 0.x on the minor (`robot-components>=0.2,<0.3`), and pin the
source by tag in `[tool.uv.sources]` (`tag = "v0.2.1"`, or `rev = "<sha>"` until a tag exists), never
`branch = "main"`.

## Prior art

[SemVer 2.0](https://semver.org), [Keep a Changelog 1.1](https://keepachangelog.com/en/1.1.0/),
[towncrier](https://towncrier.readthedocs.io) (as pip, pytest and attrs use it), griffe for Python API breaks, and
`buf breaking` for contract breaks.
