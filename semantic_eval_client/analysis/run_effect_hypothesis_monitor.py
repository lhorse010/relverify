from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vla_runtime.plan_spec_hypothesis_monitor import (  # noqa: E402
    EffectTriggeredHypothesisMonitor,
)


DEFAULT_MANIFEST = PACKAGE_ROOT / "data" / "relverify_compact" / "libero10_predicate_traces.jsonl"
DEFAULT_SPEC_DIR = PACKAGE_ROOT / "plan_specs"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "data" / "effect_hypothesis_monitor_eval"


@dataclass
class Counts:
    total: int = 0
    success: int = 0
    failure: int = 0
    tp: int = 0
    fn: int = 0
    fp: int = 0
    tn: int = 0

    @property
    def recall(self) -> float:
        return self.tp / self.failure if self.failure else 0.0

    @property
    def fpr(self) -> float:
        return self.fp / self.success if self.success else 0.0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def accuracy(self) -> float:
        return (self.tp + self.tn) / self.total if self.total else 0.0

    def add(self, reference_success: bool, detected: bool) -> None:
        self.total += 1
        self.success += int(reference_success)
        self.failure += int(not reference_success)
        if not reference_success and detected:
            self.tp += 1
        elif not reference_success and not detected:
            self.fn += 1
        elif reference_success and detected:
            self.fp += 1
        else:
            self.tn += 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "success": self.success,
            "failure": self.failure,
            "tp": self.tp,
            "fn": self.fn,
            "fp": self.fp,
            "tn": self.tn,
            "failure_recall": self.recall,
            "false_positive_rate": self.fpr,
            "precision": self.precision,
            "accuracy": self.accuracy,
        }


def resolve_path(path: pathlib.Path) -> pathlib.Path:
    if path.is_absolute():
        return path
    for candidate in (pathlib.Path.cwd() / path, REPO_ROOT / path, PACKAGE_ROOT / path):
        if candidate.exists():
            return candidate.resolve()
    return (REPO_ROOT / path).resolve()


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def spec_path(spec_dir: pathlib.Path, task_id: int) -> pathlib.Path:
    return spec_dir / f"libero_10_task{task_id}_plan_dag_gpt55.json"


def evaluate_episode(
    row: dict[str, Any],
    *,
    spec_dir: pathlib.Path,
    max_hypotheses: int,
) -> dict[str, Any]:
    rollout_path: pathlib.Path | None = None
    if row.get("predicate_states") is not None:
        trajectory = [
            {
                "step": int(item["step"]),
                "sg": list(item["predicates"]),
            }
            for item in row["predicate_states"]
        ]
    else:
        rollout_path = resolve_path(pathlib.Path(str(row["source_json"])))
        payload = json.loads(rollout_path.read_text(encoding="utf-8"))
        trajectory = [item for item in payload.get("trajectory", []) if "sg" in item]
    if not trajectory:
        raise ValueError(f"empty scene-graph trajectory: {row['episode_id']}")

    task_id = int(row["task_id"])
    plan_path = spec_path(spec_dir, task_id)
    monitor = EffectTriggeredHypothesisMonitor.from_spec(
        plan_path,
        max_hypotheses=max_hypotheses,
    )
    initial_scene_graph = trajectory[0]["sg"]
    initially_eligible = monitor.initialize(initial_scene_graph)
    previous_scene_graph = initial_scene_graph
    first_violation_step: int | None = None
    first_violation: dict[str, Any] | None = None
    max_hypothesis_count = 1
    effect_event_count = 0

    for item in trajectory[1:]:
        step_index = int(item.get("step", 0))
        report = monitor.update(step_index, previous_scene_graph, item["sg"])
        effect_event_count += len(report.observed_effect_events)
        max_hypothesis_count = max(max_hypothesis_count, report.hypothesis_count)
        if report.has_violation:
            first_violation_step = step_index
            first_violation = report.to_dict()
            break
        previous_scene_graph = item["sg"]

    terminal = monitor.finalize(trajectory[-1]["sg"])
    online_detected = first_violation_step is not None
    terminal_detected = not terminal.conformant
    detected = online_detected or terminal_detected
    return {
        "episode_id": str(row["episode_id"]),
        "task_id": task_id,
        "episode_idx": int(row["episode_idx"]),
        "forced_fault": row.get("forced_fault"),
        "reference_success": bool(row["success"]),
        "predicted_failure": detected,
        "online_detected": online_detected,
        "terminal_detected": terminal_detected,
        "first_violation_step": first_violation_step,
        "first_violation": first_violation,
        "initially_eligible_step_ids": initially_eligible,
        "effect_event_count": effect_event_count,
        "max_hypothesis_count": max_hypothesis_count,
        "terminal": terminal.to_dict(),
        "source_json": str(rollout_path) if rollout_path is not None else None,
        "compact_predicate_trace": rollout_path is None,
        "plan_spec": str(plan_path),
    }


def grouped_counts(
    rows: list[dict[str, Any]],
    results: list[dict[str, Any]],
    key: str,
) -> dict[str, dict[str, Any]]:
    result_by_id = {item["episode_id"]: item for item in results}
    groups: dict[str, Counts] = {}
    for row in rows:
        value = str(row.get(key, "unknown"))
        if key == "task_id":
            value = f"task{int(row[key]):02d}"
        counts = groups.setdefault(value, Counts())
        prediction = bool(result_by_id[str(row["episode_id"])]["predicted_failure"])
        counts.add(bool(row["success"]), prediction)
    return {name: counts.to_dict() for name, counts in sorted(groups.items())}


def write_group_csv(path: pathlib.Path, values: dict[str, dict[str, Any]]) -> None:
    fields = [
        "group",
        "total",
        "success",
        "failure",
        "tp",
        "fn",
        "fp",
        "tn",
        "failure_recall",
        "false_positive_rate",
        "precision",
        "accuracy",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, metrics in values.items():
            writer.writerow({"group": name, **metrics})


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Replay LIBERO trajectories with effect-triggered hypothesis monitoring."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--spec-dir", type=pathlib.Path, default=DEFAULT_SPEC_DIR)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-hypotheses", type=int, default=10_000)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    manifest_path = resolve_path(args.manifest)
    spec_dir = resolve_path(args.spec_dir)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = load_jsonl(manifest_path)
    if args.max_episodes is not None:
        rows = rows[: args.max_episodes]

    results = [
        evaluate_episode(
            row,
            spec_dir=spec_dir,
            max_hypotheses=args.max_hypotheses,
        )
        for row in rows
    ]
    counts = Counts()
    for row, result in zip(rows, results, strict=True):
        counts.add(bool(row["success"]), bool(result["predicted_failure"]))

    by_task = grouped_counts(rows, results, "task_id")
    by_fault = grouped_counts(rows, results, "forced_fault")
    predictions_path = output_dir / "episode_results.jsonl"
    with predictions_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    write_group_csv(output_dir / "by_task.csv", by_task)
    write_group_csv(output_dir / "by_fault.csv", by_fault)

    summary = {
        "method": "effect-triggered hypothesis-set conformance monitor",
        "semantics": {
            "event_triggers": "signed grounded PlanSpec effects only",
            "activation": "dependency-enabled step with satisfied preconditions",
            "completion": "active step with satisfied postconditions",
            "ambiguity": "retain every distinct legal progress hypothesis",
            "terminal_acceptance": "exists hypothesis with all steps completed and terminal goals satisfied",
        },
        "manifest": str(manifest_path),
        "spec_dir": str(spec_dir),
        "num_results": len(results),
        "metrics": counts.to_dict(),
        "by_task": by_task,
        "by_fault": by_fault,
        "outputs": {
            "episode_results": str(predictions_path),
            "by_task": str(output_dir / "by_task.csv"),
            "by_fault": str(output_dir / "by_fault.csv"),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    metrics = counts.to_dict()
    summary_md = "\n".join(
        [
            "# Effect-Triggered Hypothesis Monitor",
            "",
            "| N | Success | Failure | TP | FN | FP | TN | Recall | FPR | Precision | Accuracy |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            (
                f"| {metrics['total']} | {metrics['success']} | {metrics['failure']} | "
                f"{metrics['tp']} | {metrics['fn']} | {metrics['fp']} | {metrics['tn']} | "
                f"{metrics['failure_recall'] * 100:.1f}% | "
                f"{metrics['false_positive_rate'] * 100:.1f}% | "
                f"{metrics['precision'] * 100:.1f}% | "
                f"{metrics['accuracy'] * 100:.1f}% |"
            ),
            "",
            "Effects are the only event-level alignment triggers. Preconditions, postconditions, and terminal goals are evaluated as state-level constraints.",
            "",
        ]
    )
    (output_dir / "summary.md").write_text(summary_md, encoding="utf-8")

    print(summary_md)
    print(f"Wrote results to {output_dir}")


if __name__ == "__main__":
    main()
