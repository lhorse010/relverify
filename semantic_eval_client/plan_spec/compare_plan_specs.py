from __future__ import annotations

import argparse
import json
import pathlib
from typing import Any


def _load(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _linear_edges(plan: dict[str, Any]) -> set[tuple[int, int]]:
    steps = plan.get("steps") or []
    ids = [int(step["id"]) for step in steps]
    return set(zip(ids, ids[1:]))


def _edges(plan: dict[str, Any]) -> set[tuple[int, int]]:
    if "dependencies" not in plan and "edges" not in plan:
        return _linear_edges(plan)
    out: set[tuple[int, int]] = set()
    for edge in plan.get("dependencies", plan.get("edges", [])):
        if isinstance(edge, dict):
            out.add((int(edge.get("from", edge.get("source"))), int(edge.get("to", edge.get("target")))))
        else:
            out.add((int(edge[0]), int(edge[1])))
    return out


def _step_map(plan: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {int(step["id"]): step for step in plan.get("steps", [])}


def _fmt_edges(edges: set[tuple[int, int]]) -> str:
    if not edges:
        return "-"
    return ", ".join(f"{src}->{dst}" for src, dst in sorted(edges))


def _changed_fields(old_step: dict[str, Any], new_step: dict[str, Any]) -> list[str]:
    fields = ["name", "skill", "arguments", "precondition", "effect", "postcondition"]
    return [field for field in fields if old_step.get(field) != new_step.get(field)]


def compare(old_path: pathlib.Path, new_path: pathlib.Path) -> dict[str, Any]:
    old = _load(old_path)
    new = _load(new_path)
    old_steps = _step_map(old)
    new_steps = _step_map(new)
    old_edges = _edges(old)
    new_edges = _edges(new)

    shared_ids = sorted(set(old_steps) & set(new_steps))
    changed_steps = [
        {
            "id": step_id,
            "old_name": old_steps[step_id].get("name"),
            "new_name": new_steps[step_id].get("name"),
            "changed_fields": _changed_fields(old_steps[step_id], new_steps[step_id]),
        }
        for step_id in shared_ids
        if _changed_fields(old_steps[step_id], new_steps[step_id])
    ]
    return {
        "old_path": str(old_path),
        "new_path": str(new_path),
        "old_plan_type": old.get("plan_type", "linear_sequence"),
        "new_plan_type": new.get("plan_type", "linear_sequence"),
        "old_num_steps": len(old_steps),
        "new_num_steps": len(new_steps),
        "old_dependency_edges": sorted([list(edge) for edge in old_edges]),
        "new_dependency_edges": sorted([list(edge) for edge in new_edges]),
        "removed_edges": sorted([list(edge) for edge in old_edges - new_edges]),
        "added_edges": sorted([list(edge) for edge in new_edges - old_edges]),
        "changed_steps": changed_steps,
        "added_step_ids": sorted(set(new_steps) - set(old_steps)),
        "removed_step_ids": sorted(set(old_steps) - set(new_steps)),
    }


def print_summary(diff: dict[str, Any]) -> None:
    old_edges = {tuple(edge) for edge in diff["old_dependency_edges"]}
    new_edges = {tuple(edge) for edge in diff["new_dependency_edges"]}
    removed = {tuple(edge) for edge in diff["removed_edges"]}
    added = {tuple(edge) for edge in diff["added_edges"]}
    print(f"Old: {diff['old_path']}")
    print(f"New: {diff['new_path']}")
    print(f"Plan type: {diff['old_plan_type']} -> {diff['new_plan_type']}")
    print(f"Steps: {diff['old_num_steps']} -> {diff['new_num_steps']}")
    print(f"Old edges: {_fmt_edges(old_edges)}")
    print(f"New edges: {_fmt_edges(new_edges)}")
    print(f"Removed edges: {_fmt_edges(removed)}")
    print(f"Added edges: {_fmt_edges(added)}")
    if diff["changed_steps"]:
        print("Changed steps:")
        for item in diff["changed_steps"]:
            fields = ", ".join(item["changed_fields"])
            print(f"  step {item['id']}: {item['old_name']} -> {item['new_name']} ({fields})")
    else:
        print("Changed steps: -")
    if diff["added_step_ids"]:
        print(f"Added step ids: {diff['added_step_ids']}")
    if diff["removed_step_ids"]:
        print(f"Removed step ids: {diff['removed_step_ids']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare an old linear PlanSpec with a new DAG PlanSpec.")
    parser.add_argument("--old", type=pathlib.Path, required=True)
    parser.add_argument("--new", type=pathlib.Path, required=True)
    parser.add_argument("--json-out", type=pathlib.Path)
    args = parser.parse_args()

    diff = compare(args.old, args.new)
    print_summary(diff)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(diff, indent=2, ensure_ascii=False) + "\n")
        print(f"[saved] {args.json_out}")


if __name__ == "__main__":
    main()
