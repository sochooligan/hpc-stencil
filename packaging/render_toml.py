#!/usr/bin/env python3
"""Render packaging/task.draft.toml from packaging/metadata.draft.json.

The JSON file is the single source of truth. Freeze fields are null while the
package is a draft; the renderer emits them as TODO comments so a draft TOML
cannot silently carry a placeholder value.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "metadata.draft.json"
DST = ROOT / "task.draft.toml"

HEADER = (
    "# DRAFT - generated from metadata.draft.json by render_toml.py.\n"
    "# Not for submission. Fill and freeze every TODO field, then regenerate.\n"
)


def scalar(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(scalar(v) for v in value) + "]"
    raise TypeError(f"unsupported scalar type: {type(value)!r}")


def is_scalar(value):
    return not isinstance(value, (dict, list)) or (
        isinstance(value, list) and not any(isinstance(v, dict) for v in value)
    )


def emit(table, prefix=""):
    lines = []
    if prefix:
        lines.append("")
        lines.append(f"[{prefix}]")

    # TOML requires a table's own keys before any sub-table header.
    for key, value in table.items():
        if not is_scalar(value):
            continue
        if value is None:
            lines.append(f"# {key} = TODO(freeze)")
        else:
            lines.append(f"{key} = {scalar(value)}")

    for key, value in table.items():
        if not isinstance(value, dict):
            continue
        child = f"{prefix}.{key}" if prefix else key
        lines.extend(emit(value, child))

    for key, value in table.items():
        if not (isinstance(value, list) and any(isinstance(v, dict) for v in value)):
            continue
        child = f"{prefix}.{key}" if prefix else key
        for item in value:
            lines.append("")
            lines.append(f"[[{child}]]")
            for item_key, item_value in item.items():
                if isinstance(item_value, (dict, list)):
                    raise TypeError(
                        f"nested container in array of tables: {child}.{item_key}"
                    )
                if item_value is None:
                    lines.append(f"# {item_key} = TODO(freeze)")
                else:
                    lines.append(f"{item_key} = {scalar(item_value)}")
    return lines


def main():
    data = json.loads(SRC.read_text())
    if data.get("_status") != "draft":
        raise SystemExit("refusing to render: metadata _status is not 'draft'")
    text = HEADER + "\n".join(emit(data)) + "\n"
    DST.write_text(text)
    print(f"wrote {DST} ({len(text)} bytes)")


if __name__ == "__main__":
    main()
