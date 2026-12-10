# System

The parts and how data flows through them, at a glance. Drawn by hand: replace the placeholder below with this
package's real parts (what comes in, each stage, what comes out, and the packages it hands off to).

<!-- --8<-- [start:diagram] -->
```mermaid
flowchart LR
  inputs([What comes in]) --> core[This package]
  core --> outputs([What comes out])
  upstream[(Built on: a package it uses)] -.-> core
  core -.-> downstream[(Used by: a package that uses it)]
```
<!-- --8<-- [end:diagram] -->

## The parts

| Part | Job | Code |
|---|---|---|
| TODO | TODO | `src/...` |
