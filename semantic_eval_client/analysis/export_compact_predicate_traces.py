#!/usr/bin/env python3
"""Export compact object-relation traces for public RelVerify replay.

The original rollout JSON files also contain actions, timing information, and
other policy records.  RelVerify only consumes predicate states, so this
export keeps the frozen labels and removes consecutive duplicate states.  The
result is small enough to distribute while preserving the monitor input.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "semantic_eval_client" / "metadata" / "manifest_new.jsonl"
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "semantic_eval_client"
    / "data"
    / "relverify_compact"
    / "libero10_predicate_traces.jsonl"
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def resolve_source(path_value: str) -> Path:
    path = Path(path_value).expanduser()
    candidates = [
        path,
        REPO_ROOT / path,
        REPO_ROOT
        / "semantic_eval_client"
        / "data"
        / "new"
        / "plan_spec_test_rollouts"
        / "libero_10"
        / path.parent.name
        / path.name,
        REPO_ROOT
        / "semantic_eval_client"
        / "data"
        / "plan_spec_fault_rollouts"
        / "libero_10"
        / path.parent.name
        / path.name,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    raise FileNotFoundError(f"unable to resolve rollout JSON: {path_value}")


def compact_states(payload: dict[str, Any]) -> list[dict[str, Any]]:
    states: list[dict[str, Any]] = []
    previous: tuple[str, ...] | None = None
    for item in payload.get("trajectory") or []:
        if "sg" not in item:
            continue
        predicates_by_key = {
            json.dumps(value, sort_keys=True, ensure_ascii=False): value
            for value in item["sg"]
        }
        predicate_keys = tuple(sorted(predicates_by_key))
        if predicate_keys == previous:
            continue
        states.append({
            "step": int(item.get("step", len(states))),
            "predicates": [predicates_by_key[key] for key in predicate_keys],
        })
        previous = predicate_keys
    if not states:
        raise ValueError("rollout contains no scene-graph states")
    return states


def export_row(row: dict[str, Any]) -> dict[str, Any]:
    source = resolve_source(str(row["source_json"]))
    payload = json.loads(source.read_text(encoding="utf-8"))
    return {
        "episode_id": str(row["episode_id"]),
        "task_id": int(row["task_id"]),
        "episode_idx": int(row["episode_idx"]),
        "forced_fault": row.get("forced_fault"),
        "task_description": row.get("task_description", ""),
        "success": bool(row["success"]),
        "num_control_steps": int(row.get("num_steps", len(payload.get("trajectory") or []))),
        "predicate_states": compact_states(payload),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    manifest = args.manifest.expanduser().resolve()
    output = args.output.expanduser().resolve()
    rows = [export_row(row) for row in load_jsonl(manifest)]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} compact predicate traces to {output}")


if __name__ == "__main__":
    main()
