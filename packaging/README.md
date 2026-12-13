# Verifier-side packaging drafts

These files describe the private verifier-side task package. They are not part
of the agent-visible package and must not be copied into the agent image or
into `instruction.md` / `environment/`.

- `metadata.draft.json` — source of truth for task metadata and limits.
- `task.draft.toml` — generated from the JSON by `render_toml.py`.
- `check_consistency.py` — validates metadata, TOML, limits, and the staged
  agent-side file hashes. By default it reads the sibling
  `hpc-stencil-agent` checkout; set `AGENT_PKG` to override.

The upstream provenance and BSD-style non-endorsement terms live in the
repository-level `LICENSE` and `NOTICE`. Keep them verifier-side.
