from __future__ import annotations

import argparse
import json
import os
import pathlib
from collections import defaultdict
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = PACKAGE_ROOT.parent / "data" / "generated"
SEMANTIC_EVAL_DATA_ROOT = pathlib.Path(
    os.environ.get("SEMANTIC_EVAL_DATA_ROOT", str(DEFAULT_DATA_ROOT))
)
DEFAULT_INPUT_ROOT = SEMANTIC_EVAL_DATA_ROOT / "plan_spec_fault_rollouts" / "libero_10"
DEFAULT_OUTPUT = PACKAGE_ROOT / "metadata" / "manifest.jsonl"


def _rel(path: pathlib.Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PACKAGE_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def _resolve_path(path: pathlib.Path) -> pathlib.Path:
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == PACKAGE_ROOT.name:
        return PACKAGE_ROOT.parent / path
    cwd_candidate = pathlib.Path.cwd() / path
    package_candidate = PACKAGE_ROOT / path
    repo_candidate = PACKAGE_ROOT.parent / path
    for candidate in (cwd_candidate, package_candidate, repo_candidate):
        if candidate.exists():
            return candidate
    return package_candidate


def _collect_json_paths(input_root: pathlib.Path) -> list[pathlib.Path]:
    if any(input_root.glob("*.json")):
        return sorted(input_root.glob("*.json"))
    task_dirs = sorted(p for p in input_root.glob("task*") if p.is_dir())
    paths: list[pathlib.Path] = []
    for task_dir in task_dirs:
        paths.extend(sorted(task_dir.glob("*.json")))
    return paths


def _fault_info(payload: dict[str, Any]) -> tuple[str, int | None]:
    injected = payload.get("injected_fault") or {}
    fault = payload.get("forced_fault") or injected.get("fault_type") or "unknown"
    triggered_step = injected.get("triggered_step")
    return str(fault), triggered_step


def _episode_id(payload: dict[str, Any], path: pathlib.Path) -> str:
    suite = payload.get("task_suite", "unknown")
    task_id = int(payload.get("task_id", -1))
    return f"{suite}_task{task_id:02d}_{path.stem}"


def _last_plan_monitor_entry(payload: dict[str, Any]) -> dict[str, Any] | None:
    for item in reversed(payload.get("trajectory") or []):
        entry = item.get("plan_monitor")
        if isinstance(entry, dict):
            return entry
    return None


def _terminal_plan_incomplete(payload: dict[str, Any]) -> bool:
    if "terminal_plan_incomplete" in payload:
        return bool(payload.get("terminal_plan_incomplete"))
    final_monitor = _last_plan_monitor_entry(payload)
    if final_monitor is None:
        return False
    return not bool(final_monitor.get("done", False))


def _terminal_detect_step(payload: dict[str, Any], terminal_plan_incomplete: bool) -> int | None:
    if not terminal_plan_incomplete:
        return None
    if payload.get("terminal_detect_step") is not None:
        return int(payload["terminal_detect_step"])
    for item in reversed(payload.get("trajectory") or []):
        if "step" in item:
            return int(item["step"])
    return None


def _detected(payload: dict[str, Any], terminal_plan_incomplete: bool) -> bool:
    if "detected" in payload:
        return bool(payload.get("detected"))
    return (
        payload.get("first_detect_step") is not None
        or int(payload.get("violation_count", 0)) > 0
        or terminal_plan_incomplete
    )


def _record_from_path(path: pathlib.Path, split: str) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    forced_fault, triggered_step = _fault_info(payload)
    video_path = path.with_suffix(".mp4")
    terminal_plan_incomplete = _terminal_plan_incomplete(payload)
    detected = _detected(payload, terminal_plan_incomplete)
    return {
        "episode_id": _episode_id(payload, path),
        "split": split,
        "source_json": _rel(path),
        "video_path": _rel(video_path) if video_path.exists() else None,
        "client": payload.get("client"),
        "task_suite": payload.get("task_suite"),
        "task_id": payload.get("task_id"),
        "episode_idx": payload.get("episode_idx"),
        "case_idx": payload.get("case_idx"),
        "task_description": payload.get("task_description"),
        "forced_fault": forced_fault,
        "fault_triggered_step": triggered_step,
        "success": bool(payload.get("success", False)),
        "stopped_by_monitor": bool(payload.get("stopped_by_monitor", False)),
        "num_steps": int(payload.get("num_steps", len(payload.get("trajectory") or []))),
        "detected": detected,
        "online_detected": bool(
            payload.get("online_detected")
            if "online_detected" in payload
            else payload.get("first_detect_step") is not None
            or int(payload.get("violation_count", 0)) > 0
        ),
        "terminal_plan_incomplete": terminal_plan_incomplete,
        "terminal_detect_step": _terminal_detect_step(payload, terminal_plan_incomplete),
        "first_detect_step": payload.get("first_detect_step"),
        "violation_count": int(payload.get("violation_count", 0)),
        "annotator": payload.get("annotator"),
        "task_spec_path": payload.get("task_spec_path"),
        "plan_spec_path": payload.get("plan_spec_path"),
        "gt_label": payload.get("gt_label"),
        "gt_error_type": payload.get("gt_error_type"),
        "gt_error_onset_step": payload.get("gt_error_onset_step"),
    }


def _write_summary(output: pathlib.Path, records: list[dict[str, Any]]) -> None:
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for record in records:
        task_key = f"task{int(record.get('task_id', -1)):02d}"
        counts[task_key][str(record.get("forced_fault"))] += 1
    summary = {
        "num_episodes": len(records),
        "by_task_and_fault": {task: dict(values) for task, values in sorted(counts.items())},
    }
    output.with_suffix(".summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a frozen manifest over collected semantic-eval rollouts."
    )
    parser.add_argument(
        "--input-root",
        type=pathlib.Path,
        default=DEFAULT_INPUT_ROOT,
        help="Suite directory containing taskXX rollout json/mp4 files.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT,
        help="Output manifest.jsonl path.",
    )
    parser.add_argument("--split", default="test")
    args = parser.parse_args()

    input_root = _resolve_path(args.input_root)
    paths = _collect_json_paths(input_root)
    if not paths:
        raise SystemExit(f"no json rollouts found under {input_root}")

    records = [_record_from_path(path, args.split) for path in paths]
    records.sort(key=lambda item: (item["task_id"], item["episode_id"]))

    output = _resolve_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    _write_summary(output, records)
    print(f"wrote {len(records)} records -> {output}")


if __name__ == "__main__":
    main()
