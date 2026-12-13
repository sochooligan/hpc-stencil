#!/usr/bin/env python3
"""Check prompt/metadata consistency and the draft/final lifecycle.

Run from anywhere; paths are resolved relative to this file. The agent-visible
package is the sibling directory ``hpc-stencil-agent`` by default; override
with ``AGENT_PKG`` if the two checkouts live elsewhere.
"""
import json
import hashlib
import os
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PKG = Path(
    os.environ.get("AGENT_PKG", ROOT.parent.parent / "hpc-stencil-agent")
).resolve()

errors = []


def check(condition, message):
    if condition:
        print(f"OK: {message}")
    else:
        errors.append(message)
        print(f"FAIL: {message}")


def main():
    meta = json.loads((ROOT / "metadata.draft.json").read_text())
    prompt = (PKG / "prompt.md").read_text()
    toml = tomllib.loads((ROOT / "task.draft.toml").read_text())

    status = meta.get("_status")
    check(status in {"draft", "final"}, "metadata _status is draft or final")
    check(bool(meta.get("_freeze_todo")), "freeze TODO list is present")
    check(meta.get("acquisition_mode") == "self-generated",
          "acquisition_mode is self-generated")
    upstream = meta.get("upstream", {})
    check(upstream.get("code_copied") is False, "upstream code_copied is false")
    check(bool(upstream.get("commit")), "upstream commit is pinned")

    limits = meta["limits"]
    memory = limits["memory_mb"]
    cpus = limits["cpus"]
    storage_gib = limits["storage_mb"] // 1024

    # --- prompt <-> metadata limits -------------------------------------
    check(f"{memory} MiB" in prompt, f"prompt states memory {memory} MiB")
    check(f"{cpus} vCPU" in prompt, f"prompt states {cpus} vCPU")
    check(f"{storage_gib} GiB" in prompt, f"prompt states storage {storage_gib} GiB")
    check("no network" in prompt, "prompt states no network")
    check(
        all(token in prompt for token in ("p95", "1.5", "2.0")),
        "prompt derives the timeout from p95 x 1.5-2.0",
    )
    for stale in ("512 MiB", "1 CPU core", "One CPU core", "30 seconds", "120 seconds"):
        check(stale not in prompt, f"prompt no longer contains {stale!r}")

    # --- metadata hashes match the staged sources ------------------------
    for entry in meta["files"]:
        data = (PKG / entry["path"]).read_bytes()
        check(
            hashlib.sha256(data).hexdigest() == entry["sha256"],
            f"metadata sha256 matches {entry['path']}",
        )
        check(
            len(data) == entry["bytes"],
            f"metadata byte count matches {entry['path']}",
        )

    # --- JSON <-> TOML ---------------------------------------------------
    check(toml.get("task_id") == meta["task_id"], "task_id matches between JSON and TOML")
    check(toml.get("version") == meta["version"], "version matches between JSON and TOML")
    check(toml["limits"] == limits, "limits match between JSON and TOML")
    check(
        toml["verifier"]["environment_mode"] == "separate",
        "verifier.environment_mode is separate",
    )
    check(len(toml["files"]) == 5, "TOML lists exactly five whitelisted files")
    check(len(toml["artifacts"]) == 1, "TOML lists one artifacts entry")
    check(
        toml["artifacts"][0]["max_bytes"] <= 1048576,
        "artifact replay stays within 1 MiB",
    )

    # --- lifecycle -------------------------------------------------------
    anchors = meta["anchors"]
    freeze_fields = {
        "agent_image": meta["agent_image"],
        "verifier_image": meta["verifier_image"],
        "verifier_timeout_sec": meta["timeouts"]["verifier_timeout_sec"],
        "train_timeout_sec": meta["timeouts"]["train_timeout_sec"],
        "max_train_calls": meta["max_train_calls"],
        "anchors.sha256": anchors["sha256"],
    }
    if status == "draft":
        unfrozen = [k for k, v in freeze_fields.items() if v is not None]
        check(not unfrozen, f"draft keeps freeze fields null (found {unfrozen})")
        check(not anchors["frozen"], "draft anchors are not marked frozen")
    else:
        missing = [k for k, v in freeze_fields.items() if v is None]
        check(not missing, f"final metadata has all freeze fields (missing {missing})")
        check(anchors["frozen"] is True, "final anchors are marked frozen")

    if errors:
        print(f"\n{len(errors)} check(s) failed")
        return 1
    print("\nall consistency checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
