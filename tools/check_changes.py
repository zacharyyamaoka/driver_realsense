#!/usr/bin/env python3
"""Did this change to the code come with a change fragment? Exit 1 when src/ or cpp/ changed and none was added.

    python3 tools/check_changes.py                     # against origin/main (committed and uncommitted work)
    python3 tools/check_changes.py --base <ref|sha>    # against another base (CI: the PR base, or the push's before)

The convention (versioning/1, Zach 2026-12-12): docs/explanation/versioning.md; how to write a fragment:
changes/README.md. Stdlib + git only. Template machinery (package_template): fix it in the template, then
`copier update`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).absolute().parent.parent
sys.path.insert(0, str(Path(__file__).absolute().parent))
from release import FRAGMENT, TYPES  # noqa: E402  one table of types, shared with the release

# src/ and cpp/ at the root (one language) or src/ inside a language lane (python/src, js/src).
CODE_ROOTS = {"src", "cpp"}
LANES = {"python", "js", "cpp"}


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)


def is_code(path: str) -> bool:
    parts = Path(path).parts
    return bool(parts) and (parts[0] in CODE_ROOTS or (len(parts) > 2 and parts[0] in LANES and parts[1] == "src"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", default="origin/main", help="what to compare against (default: origin/main)")
    args = parser.parse_args(argv)

    fork = git("merge-base", args.base, "HEAD")
    if fork.returncode != 0:
        print(f"check_changes: cannot find base {args.base!r} (fetch it, or pass --base)\n{fork.stderr}",
              file=sys.stderr)
        return 2
    fork_point = fork.stdout.strip()
    # WHY against the working tree, untracked files included: a fragment written but not yet committed counts, so the
    # check gives the same answer before and after `git commit`.
    changed = git("diff", "--name-only", "--no-renames", fork_point).stdout.splitlines()
    added = git("diff", "--name-only", "--no-renames", "--diff-filter=A", fork_point).stdout.splitlines()
    untracked = git("ls-files", "--others", "--exclude-standard").stdout.splitlines()
    changed += untracked
    added += untracked

    code = sorted(path for path in set(changed) if is_code(path))
    new_fragments = sorted(
        path for path in set(added)
        if Path(path).parent.as_posix() == "changes" and path.endswith(".md") and Path(path).name.lower() != "readme.md"
    )
    bad = [path for path in new_fragments if not ((m := FRAGMENT.match(Path(path).name)) and m["type"] in TYPES)]
    if bad:
        print("check_changes: fragment names must be changes/<slug>.<type>.md, type one of "
              f"{', '.join(TYPES)}:\n" + "\n".join(f"  {path}" for path in bad), file=sys.stderr)
        return 1
    # WHY a CHANGELOG change also counts: `tools/release.py` turns the fragments into a CHANGELOG section and deletes
    # them, so a push that holds both the change and its release adds no fragment yet did record the change.
    released = "CHANGELOG.md" in changed
    if code and not new_fragments and not released:
        listing = "\n".join(f"  {path}" for path in code[:20]) + ("\n  ..." if len(code) > 20 else "")
        print(f"check_changes: the code changed since {args.base} but no change fragment was added:\n{listing}\n"
              "Add one: changes/<slug>.<type>.md, type one of " + ", ".join(TYPES) +
              " (`trivial` for a change no reader needs to hear about). See changes/README.md.", file=sys.stderr)
        return 1
    summary = (f"{len(new_fragments)} new fragment(s)" if new_fragments else
               "a release (CHANGELOG.md changed)" if released else "no code change")
    print(f"check_changes: ok vs {args.base}: {len(code)} code file(s) changed, {summary}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
