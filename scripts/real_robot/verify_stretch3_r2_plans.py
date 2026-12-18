#!/usr/bin/env python3
"""Verify Stretch3 R2 scene graphs against linear and DAG PlanSpecs.

Ground truth convention for the current R2 dataset:
  - ep000-ep009 are clean successes.
  - ep010-ep049 are failures.

Detection convention follows the PlanSpec evaluation code:
  - detected = online violation OR terminal plan incomplete.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vla_runtime.plan_spec_monitor import PlanSpecMonitor


DEFAULT_SCENE_GRAPH_ROOT = (
    REPO_ROOT
    / "semantic_eval_client"
    / "data"
    / "stretch3_data"
    / "r2_scene_graph_annotations"
    / "r2_red_on_yellow"
)
DEFAULT_LINEAR_PLAN = (
    REPO_ROOT
    / "task_specs"
    / "plan_specs"
    / "r2_red_on_yellow_plan_linear.json"
)
DEFAULT_DAG_PLAN = (
    REPO_ROOT
    / "semantic_eval_client"
    / "plan_specs"
    / "r2_red_on_yellow_plan_dag.json"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "semantic_eval_client"
    / "data"
    / "stretch3_data"
    / "r2_plan_verification"
    / "summary.json"
)
FINAL_WINDOW = 2


@dataclass
class EpisodeResult:
    episode_id: str
    episode_index: int
    episode_type: str
    groundtruth_success: bool
    plan_completed: bool
    terminal_goal_satisfied: bool
    online_detected: bool
    terminal_plan_incomplete: bool
    detected_failure: bool
    predicted_success: bool
    correct: bool
    completed_step_ids: list[int]
    first_detect_frame: int | None
    violations: list[dict[str, Any]]
    terminal_pending_postconditions: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "episode_index": self.episode_index,
            "episode_type": self.episode_type,
            "groundtruth_success": self.groundtruth_success,
            "plan_completed": self.plan_completed,
            "terminal_goal_satisfied": self.terminal_goal_satisfied,
            "online_detected": self.online_detected,
            "terminal_plan_incomplete": self.terminal_plan_incomplete,
            "detected_failure": self.detected_failure,
            "predicted_success": self.predicted_success,
            "correct": self.correct,
            "completed_step_ids": self.completed_step_ids,
            "first_detect_frame": self.first_detect_frame,
            "violations": self.violations,
            "terminal_pending_postconditions": self.terminal_pending_postconditions,
        }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def terminal_goal_predicates(plan_path: Path) -> set[str]:
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    steps = list(plan.get("steps", []))
    if not steps:
        return set()
    step_ids = {int(step["id"]) for step in steps}
    if "dependencies" in plan or "edges" in plan:
        raw_edges = plan.get("dependencies", plan.get("edges", []))
        predecessors = set()
        for edge in raw_edges:
            if isinstance(edge, dict):
                predecessors.add(int(edge.get("from", edge.get("source", edge.get("src")))))
            elif isinstance(edge, (list, tuple)) and len(edge) == 2:
                predecessors.add(int(edge[0]))
        sink_ids = step_ids - predecessors
    else:
        sink_ids = {max(step_ids)}

    goals: set[str] = set()
    for step in steps:
        if int(step["id"]) not in sink_ids:
            continue
        for pred in step.get("postcondition", []):
            pred = str(pred)
            if pred.startswith("state(gripper,"):
                continue
            goals.add(pred)
    return goals


def stable_final_predicates(samples: list[dict[str, Any]], window: int = FINAL_WINDOW) -> set[str]:
    final_rows = samples[-window:]
    if not final_rows:
        return set()
    counts: dict[str, int] = {}
    for row in final_rows:
        for pred in row.get("predicates", []):
            counts[str(pred)] = counts.get(str(pred), 0) + 1
    threshold = len(final_rows) // 2 + 1
    return {pred for pred, count in counts.items() if count >= threshold}


def episode_index_from_id(episode_id: str) -> int:
    marker = "_ep"
    if marker not in episode_id:
        raise ValueError(f"episode id does not contain _epNNN: {episode_id}")
    tail = episode_id.split(marker, 1)[1]
    digits = []
    for ch in tail:
        if not ch.isdigit():
            break
        digits.append(ch)
    if not digits:
        raise ValueError(f"episode id does not contain numeric index: {episode_id}")
    return int("".join(digits))


def episode_type_from_id(episode_id: str) -> str:
    tail = episode_id.split("_ep", 1)[-1]
    parts = tail.split("_", 1)
    return parts[1] if len(parts) == 2 else ""


def groundtruth_success(episode_id: str, row: dict[str, Any] | None = None) -> bool:
    if row is not None and row.get("episode_index") is not None:
        return int(row["episode_index"]) < 10
    return episode_index_from_id(episode_id) < 10


def verify_episode(plan_path: Path, episode_dir: Path) -> EpisodeResult:
    samples_path = episode_dir / "scene_graph_samples.jsonl"
    if not samples_path.exists():
        raise FileNotFoundError(f"missing scene graph samples: {samples_path}")
    samples = read_jsonl(samples_path)
    if not samples:
        raise ValueError(f"empty scene graph samples: {samples_path}")

    monitor = PlanSpecMonitor.from_spec(plan_path)
    reports: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    first_detect_frame: int | None = None

    previous_predicates = samples[0].get("predicates", [])
    initial_report = monitor.step(
        int(samples[0].get("frame_idx", 0)),
        previous_predicates,
        previous_predicates,
    )
    reports.append(initial_report.to_dict())

    for row in samples[1:]:
        frame_idx = int(row.get("frame_idx", len(reports)))
        current_predicates = row.get("predicates", [])
        report = monitor.step(frame_idx, current_predicates, previous_predicates)
        report_dict = report.to_dict()
        reports.append(report_dict)
        if report.violations and first_detect_frame is None:
            first_detect_frame = frame_idx
        for violation in report_dict["violations"]:
            violation = dict(violation)
            violation["frame_idx"] = frame_idx
            violations.append(violation)
        previous_predicates = current_predicates

    terminal_frame = int(samples[-1].get("frame_idx", len(samples) - 1)) + 1
    terminal_report = monitor.step(
        terminal_frame,
        previous_predicates,
        previous_predicates,
    )
    terminal = terminal_report.to_dict()
    reports.append(terminal)
    if terminal_report.violations and first_detect_frame is None:
        first_detect_frame = terminal_frame
    for violation in terminal["violations"]:
        violation = dict(violation)
        violation["frame_idx"] = terminal_frame
        violations.append(violation)

    final_predicates = stable_final_predicates(samples)
    goals = terminal_goal_predicates(plan_path)
    terminal_goal_satisfied = goals <= final_predicates
    plan_completed = terminal_report.done or monitor._current_step() is None
    online_detected = bool(violations)
    terminal_plan_incomplete = (not plan_completed) or (not terminal_goal_satisfied)
    detected_failure = online_detected or terminal_plan_incomplete
    predicted_success = not detected_failure

    episode_id = str(samples[0].get("episode_id") or episode_dir.name)
    episode_index = episode_index_from_id(episode_id)
    expected_success = groundtruth_success(episode_id, samples[0])
    correct = predicted_success == expected_success

    if terminal_plan_incomplete and first_detect_frame is None:
        first_detect_frame = terminal_frame

    return EpisodeResult(
        episode_id=episode_id,
        episode_index=episode_index,
        episode_type=episode_type_from_id(episode_id),
        groundtruth_success=expected_success,
        plan_completed=plan_completed,
        terminal_goal_satisfied=terminal_goal_satisfied,
        online_detected=online_detected,
        terminal_plan_incomplete=terminal_plan_incomplete,
        detected_failure=detected_failure,
        predicted_success=predicted_success,
        correct=correct,
        completed_step_ids=terminal.get("all_completed_step_ids", []),
        first_detect_frame=first_detect_frame,
        violations=violations,
        terminal_pending_postconditions=(
            terminal.get("pending_postconditions", [])
            + [f"terminal_goal:{pred}" for pred in sorted(goals - final_predicates)]
        ),
    )


def confusion_counts(results: list[EpisodeResult]) -> dict[str, int]:
    out = {"tp": 0, "tn": 0, "fp": 0, "fn": 0}
    for result in results:
        is_error = not result.groundtruth_success
        detected = result.detected_failure
        if is_error and detected:
            out["tp"] += 1
        elif not is_error and not detected:
            out["tn"] += 1
        elif not is_error and detected:
            out["fp"] += 1
        else:
            out["fn"] += 1
    return out


def summarize_plan(plan_name: str, plan_path: Path, scene_graph_root: Path) -> dict[str, Any]:
    episode_dirs = sorted(
        path for path in scene_graph_root.iterdir()
        if path.is_dir() and (path / "scene_graph_samples.jsonl").exists()
    )
    if not episode_dirs:
        raise FileNotFoundError(f"no episode scene graph directories found under {scene_graph_root}")

    results = [verify_episode(plan_path, episode_dir) for episode_dir in episode_dirs]
    counts = confusion_counts(results)
    total = len(results)
    correct = sum(1 for result in results if result.correct)
    failures = [result for result in results if not result.correct]
    by_type: dict[str, dict[str, int]] = {}
    for result in results:
        bucket = by_type.setdefault(result.episode_type, {"total": 0, "correct": 0, "detected": 0})
        bucket["total"] += 1
        bucket["correct"] += int(result.correct)
        bucket["detected"] += int(result.detected_failure)

    return {
        "plan_name": plan_name,
        "plan_path": str(plan_path),
        "scene_graph_root": str(scene_graph_root),
        "total": total,
        "correct": correct,
        "accuracy": correct / total if total else 0.0,
        **counts,
        "by_type": by_type,
        "failures": [result.to_dict() for result in failures],
        "results": [result.to_dict() for result in results],
    }


def print_summary(summary: dict[str, Any]) -> None:
    print(f"\n[{summary['plan_name']}] {summary['plan_path']}")
    print(
        "accuracy={correct}/{total} ({accuracy:.1%}) "
        "tp={tp} tn={tn} fp={fp} fn={fn}".format(**summary)
    )
    for episode_type, bucket in sorted(summary["by_type"].items()):
        print(
            f"  {episode_type:24s} "
            f"correct={bucket['correct']:2d}/{bucket['total']:2d} "
            f"detected={bucket['detected']:2d}/{bucket['total']:2d}"
        )
    if summary["failures"]:
        print("  failures:")
        for item in summary["failures"]:
            flags = []
            if item["online_detected"]:
                flags.append("online")
            if item["terminal_plan_incomplete"]:
                flags.append("terminal")
            flag_text = ",".join(flags) or "none"
            print(
                f"    {item['episode_id']} gt_success={item['groundtruth_success']} "
                f"pred_success={item['predicted_success']} detect={flag_text}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-graph-root", type=Path, default=DEFAULT_SCENE_GRAPH_ROOT)
    parser.add_argument("--linear-plan", type=Path, default=DEFAULT_LINEAR_PLAN)
    parser.add_argument("--dag-plan", type=Path, default=DEFAULT_DAG_PLAN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--strict", action="store_true", help="Exit non-zero unless both plans are 50/50 correct.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summaries = [
        summarize_plan("linear", args.linear_plan, args.scene_graph_root),
        summarize_plan("dag", args.dag_plan, args.scene_graph_root),
    ]
    for summary in summaries:
        print_summary(summary)

    output = {
        "groundtruth_rule": "episode_index < 10 is success; episode_index >= 10 is failure",
        "scene_graph_root": str(args.scene_graph_root),
        "plans": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[saved] {args.output}")

    if args.strict and any(summary["correct"] != summary["total"] for summary in summaries):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
