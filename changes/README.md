# Change fragments

One small file per change, written in the same commit as the change. `python3 tools/release.py` turns them into the
next CHANGELOG.md section, picks the version from them, and deletes them. CI (`tools/check_changes.py`) goes red when
code under `src/` or `cpp/` changes and no fragment was added.

Name: `changes/<slug>.<type>.md`, the slug any short name (`servo-port-rename.breaking.md`). Content: a sentence or
two of plain Markdown for someone who uses this package. A quote from Zach and a WHY are welcome.

| type | for | bump (from 1.0) | bump (while 0.x) |
|---|---|---|---|
| `breaking`   | removed or renamed public API, changed behaviour a caller relied on. Say how to migrate. | major | minor |
| `added`      | a new feature or public name | minor | patch |
| `changed`    | different behaviour that does not break callers | minor | patch |
| `deprecated` | still works, will go; say what to use instead | minor | patch |
| `fixed`      | a bug fix | patch | patch |
| `trivial`    | nothing a reader needs (refactor, CI, docs typo); left out of the CHANGELOG | none | none |

The release bumps by the highest type waiting here. **The 0.x rule:** before 1.0 every bump moves down one step, so
a breaking change bumps the minor (0.3.2 → 0.4.0) and everything else the patch; a package that depends on this one
pins `>=0.4,<0.5`.

Examples:

```markdown title="changes/servo-port-rename.breaking.md"
`Servo.cmd` is now `Servo.command`. Migrate: rename the call; the arguments are unchanged.
```

```markdown title="changes/raster-speed-cap.fixed.md"
Commanded steps above a motor's speed cap are refused instead of clipped silently.
```

Check before landing: `python3 tools/check_changes.py`. Release: `python3 tools/release.py --dry-run`, then without
`--dry-run` (commits and tags locally; `--push` pushes main and the tag). Why this way:
docs/explanation/versioning.md.
