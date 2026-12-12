# driver-realsense: for agents

This repo follows Zach's package standard (github.com/zacharyyamaoka/package_template; `uvx copier update --trust` pulls
template changes). Its shape is the contract between packages, so keep it:

- **README is the cover page, docs/ is the content** (Zach, 2026-12-11: "really slim it down... most of the stuff
  should be in the documentation"). The README holds exactly: title, hero (`docs/assets/hero.png`, the first gallery
  example's first figure, refreshed by every docs build: commit it), the one-line summary, the links row, `## Quick
  start`, `## Built on`, `## Used by`, `MIT`. Scope, the docs map, decisions live in docs/.
  README sections between `--8<-- [start:x]` / `[end:x]` markers are included into the docs home verbatim; write
  them once, in the README.
- **docs/ has four kinds** (Diátaxis): tutorial/ (learning, simple → complex), how-to/ (one goal each), reference/
  (generated from docstrings — write docstrings, not pages), explanation/ (contract.md, why). Decisions are
  docs/peps/NNNN-slug.md, shown under the Explanation tab (see the "Record decisions" block below). Plus the gallery,
  built from `examples/plot_NN_*.py`, run on every docs build.
- **One language, so its files sit at the root:** src/, tests/, examples/, pyproject.toml. A second language
  (`copier update`, answer `languages` again) moves Python into python/ beside js/ or cpp/.
- **package.toml holds facts about this package only.** Built on is generated from it; Used by is generated from the
  other packages' built_on and from every pyproject.toml that depends on this distribution
  (`python3 tools/package_graph.py --write --roots ~`). Never hand-edit either section.
- **Show, don't tell** (Zach, 2026-12-10: "A picture is worth 1000 words, wherever possible include diagrams,
  videos, images"). Every docs page that explains something leads with a picture of it:
  - **Home:** a hero that says at a glance what this is: a short muted looping video (or GIF) of the real thing
    working, else an image of its output, else the system diagram (the default). Media go in docs/assets/.
  - **explanation/system.md:** a Mermaid flowchart of the parts and how data flows between them. Hand-drawn; keep
    it true. It is also the home hero until a video replaces it.
  - **explanation/domain-model.md:** generated from the code (types, fields, functions as pseudocode + a block
    diagram). Add a few lines on what the types mean; never hand-copy the types.
  - **Every gallery example draws a picture of its real result** (the package's own image output, or a matplotlib
    figure of the real values it printed; 16:10, large text, so it reads as a card). One that only prints fails
    `mkdocs build --strict` (tools/mkdocs_hooks/gallery_cards.py names it). Look at gallery/ as a reader would
    before calling docs done: every card a sensible picture, titles readable.
  - How-to pages: a screenshot or diagram of the result beside the steps. Every picture shows the REAL thing (a
    captured run, real output); never a mock-up presented as the product.
- **Every change to the code adds a change fragment** in the same commit: `changes/<slug>.<type>.md`, type one of
  breaking / added / changed / deprecated / fixed / trivial, a sentence or two for a user (changes/README.md). CI's
  `tools/check_changes.py` is red without one. Never edit pyproject's version or CHANGELOG.md by hand:
  `python3 tools/release.py --dry-run`, then without `--dry-run`, bumps, writes the CHANGELOG and tags `vX.Y.Z`; it
  pushes only with `--push`, which is the owner's call (a tag can publish). docs/explanation/versioning.md says why.
- **Reports** (HTML about work done) go in reports/, never docs/.
- **Check the shape before landing:** `uvx --from git+https://github.com/zacharyyamaoka/package_template package-standard`
  lints this repo against the newest template (`--pinned`: against the version it records; CI runs that). Each failure
  says how to fix it. A deliberate exception goes in pyproject.toml `[tool.repo-review] ignore = ["PSnnn"]` with a WHY.
  The PD checks are Zach's docs preferences (a picture first, degrees, syntax-highlighted code, domain names, no
  template placeholders left); `--select PD --build` also runs `mkdocs build --strict`. Run them before calling docs done.

Run: `uv run --project . --group dev pytest -q tests` · docs: `uv run --project . --group docs mkdocs serve`

## Docs: rendered view first, the real source one click away

When a docs page renders something that is defined in code (a dataclass's fields as a table, a model's equation, a
contract's port diagram), show it in MkDocs Material content tabs:

- **First tab: the rendered view** (`=== "Table"`, `=== "Equation"`, `=== "Diagram"`). **Then `=== "Source"`** with the
  exact lines of the file, pulled in at build time by `pymdownx.snippets` (`--8<-- "src/pkg/file.py:FIRST:LAST"`
  inside a fenced block with `title=` and `linenums=`). Never a hand-typed or reformatted copy of the code.
- Turn on `pymdownx.tabbed` (`alternate_style: true`) and the theme feature `content.tabs.link`. Then choosing Source
  once switches every block on every page, and the choice is remembered.
- Never put a heading inside a tab, because Material's table of contents cannot see it. Tabs wrap blocks that sit
  under a heading.
- Where it helps, give each table row a link to the line that defines it on GitHub
  (`…/blob/main/<path>#L<n>`), for example a `source` column holding `L42`.
- Pages written by a generator compute these line ranges from the code (`ast` / `inspect`), so the
  generated-docs-are-current test catches drift.

WHY (Zach, 2026-12-10): picked from five options ("lets do the tabs and where appropriate and helpful you can also add
source link on the rows"). Reference implementation: robot_models `tools/make_type_docs.py` (`tabs`, `snippet`,
`source_links`), live at https://zacharyyamaoka.github.io/robot_models/reference/types/bldc_motor/.

<!-- decisions:begin -->
## Record decisions

This package keeps one markdown file per decision in `docs/peps/NNNN-slug.md` — numbered,
append-only, readable as an Obsidian Base (vault `Decisions/BASE - Decisions.base`).

- **When:** a call with a real alternative that lost — an API shape, a dependency, a data
  format, a default, a trade-off Zach stated. Not a bug fix, not a rename. Tiny calls stay as an
  inline `WHY:` comment; a call that must survive a rewrite gets a record.
- **How:** `python3 ~/zach_brain/Settings/Scripts/decisions.py new <this repo> "<the decision as a sentence>"`,
  then fill it in: context (quote Zach verbatim when he made the call), options, decision, consequences.
- **Link it:** `related:` and the body use wikilinks — `[[0003-slug]]` for this repo's records,
  `[[Decisions/<repo>/0001-slug|<repo> 0001]]` for another package's, `[[PROJECT - X]]` for vault notes.
  Point the code at it: `# WHY: <one line> — see docs/peps/NNNN-slug.md`.
- **Never rewrite an old record to match new code.** A reversed call is a new record with
  `supersedes: "[[NNNN-old]]"`; set the old one's `status: superseded` and `superseded_by:`.
- Name the new record in your handoff in one line.
<!-- decisions:end -->

## Docs: rendered view first, the real source one click away

When a docs page renders something that is defined in code (a dataclass's fields as a table, a model's equation, a
contract's port diagram), show it in MkDocs Material content tabs:

- **First tab: the rendered view** (`=== "Table"`, `=== "Equation"`, `=== "Diagram"`). **Then `=== "Source"`** with the
  exact lines of the file, pulled in at build time by `pymdownx.snippets` (`--8<-- "src/pkg/file.py:FIRST:LAST"`
  inside a fenced block with `title=` and `linenums=`). Never a hand-typed or reformatted copy of the code.
- Turn on `pymdownx.tabbed` (`alternate_style: true`) and the theme feature `content.tabs.link`. Then choosing Source
  once switches every block on every page, and the choice is remembered.
- Never put a heading inside a tab, because Material's table of contents cannot see it. Tabs wrap blocks that sit
  under a heading.
- Where it helps, give each table row a link to the line that defines it on GitHub
  (`…/blob/main/<path>#L<n>`), for example a `source` column holding `L42`.
- Pages written by a generator compute these line ranges from the code (`ast` / `inspect`), so the
  generated-docs-are-current test catches drift.

WHY (Zach, 2026-12-10): picked from five options ("lets do the tabs and where appropriate and helpful you can also add
source link on the rows"). Reference implementation: robot_models `tools/make_type_docs.py` (`tabs`, `snippet`,
`source_links`), live at https://zacharyyamaoka.github.io/robot_models/reference/types/bldc_motor/.
