---
type: decision
id: "0001"
title: "driver-realsense follows the package standard (package_template)"
package: driver-realsense
status: accepted
date: 2026-12-10
decided_by: Zach
supersedes:
superseded_by:
related: ["[[Package Decisions — Standard (2026-12-10)]]", "[[Standard Software Package Git Templates]]"]
tags: [decision]
---

# 0001 · driver-realsense follows the package standard (package_template)

## Context

Zach, 2026-12-10 (zach_brain "Standard Software Package Git Templates"): "all of my packages it would be nice if I get
a standard format for them … so all the software I am making kinda has the same shape."

## Options

- A hand-made layout per repo: what came before; every repo differed and docs/ became a drawer of report builders.
- A stock generator template unchanged (scientific-python/cookie): no Diátaxis folders, no gallery, no dependency graph.
- **package_template** (copier): Diátaxis docs on MkDocs Material, a light README map, language lanes, generated
  Built on / Used by, and these decision records.

## Decision

Generated from github.com/zacharyyamaoka/package_template; `uvx copier update --trust` pulls template changes.

## Consequences

Every package reads the same way and restyles together. Changes to the shape go into the template, never one repo.
