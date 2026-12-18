from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any

from openpyxl import load_workbook


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semantic_eval_client.analysis.run_effect_hypothesis_monitor import (  # noqa: E402
    Counts,
    evaluate_episode as evaluate_simulation_episode,
    grouped_counts,
    load_jsonl,
    resolve_path,
    write_group_csv,
)
from vla_runtime.relverify_monitor import (  # noqa: E402
    RelVerifyMonitor,
)


DEFAULT_OUTPUT_ROOT = PACKAGE_ROOT / "data" / "relverify_eval"
DEFAULT_COMPACT_TRACES = (
    PACKAGE_ROOT / "data" / "relverify_compact" / "libero10_predicate_traces.jsonl"
)
DEFAULT_MANIFEST = (
    DEFAULT_COMPACT_TRACES
    if DEFAULT_COMPACT_TRACES.exists()
    else PACKAGE_ROOT / "metadata" / "manifest_new.jsonl"
)
DEFAULT_SPEC_DIR = PACKAGE_ROOT / "plan_specs"
DEFAULT_REVIEW_WORKBOOK = (
    PACKAGE_ROOT / "data" / "step_tracking_human_review" / "real_robot_review.xlsx"
)


@dataclass(frozen=True)
class RealTaskConfig:
    name: str
    review_sheet: str
    spec_path: pathlib.Path
    scene_graph_root: pathlib.Path


REAL_TASKS = (
    RealTaskConfig(
        name="banana_then_apple_on_blue_plate",
        review_sheet="banana_then_apple",
        spec_path=PACKAGE_ROOT / "plan_specs" / "r1_banana_then_apple_blue_plate_plan_dag.json",
        scene_graph_root=(
            PACKAGE_ROOT
            / "data"
            / "stretch3_data"
            / "banana_then_apple_on_blue_plate"
        ),
    ),
    RealTaskConfig(
        name="red_block_on_yellow_block",
        review_sheet="red_on_yellow",
        spec_path=PACKAGE_ROOT / "plan_specs" / "r2_red_on_yellow_plan_dag.json",
        scene_graph_root=(
            PACKAGE_ROOT
            / "data"
            / "stretch3_data"
            / "red_block_on_yellow_block"
        ),
    ),
)


def episode_index(episode_id: str) -> int:
    match = re.search(r"_ep(\d+)_", episode_id)
    if not match:
        raise ValueError(f"episode id has no numeric index: {episode_id}")
    return int(match.group(1))


def episode_type(episode_id: str) -> str:
    match = re.search(r"_ep\d+_(.+)$", episode_id)
    if not match:
        raise ValueError(f"episode id has no type suffix: {episode_id}")
    return match.group(1)


def parse_step_ids(value: Any) -> set[int]:
    return {
        int(item)
        for item in re.findall(r"(?m)^\s*(\d+)\s*:", str(value or ""))
    }


def load_human_steps(workbook_path: pathlib.Path) -> dict[str, dict[int, set[int]]]:
    workbook = load_workbook(workbook_path, read_only=True, data_only=True)
    output: dict[str, dict[int, set[int]]] = {}
    for sheet in workbook.worksheets:
        headers = {
            str(cell.value): index
            for index, cell in enumerate(sheet[1], start=1)
            if cell.value is not None
        }
        task_rows: dict[int, set[int]] = {}
        for row_index in range(2, sheet.max_row + 1):
            video_path = str(sheet.cell(row_index, headers["video_path"]).value or "")
            task_rows[episode_index(video_path)] = parse_step_ids(
                sheet.cell(row_index, headers["human_completed_steps"]).value
            )
        output[sheet.title] = task_rows
    return output


def load_scene_graph_samples(episode_dir: pathlib.Path) -> list[dict[str, Any]]:
    path = episode_dir / "scene_graph.jsonl"
    if not path.exists():
        path = episode_dir / "scene_graph_samples.jsonl"
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def evaluate_real_episode(
    episode_dir: pathlib.Path,
    *,
    config: RealTaskConfig,
    human_completed_step_ids: set[int],
    max_hypotheses: int,
) -> dict[str, Any]:
    samples = load_scene_graph_samples(episode_dir)
    if not samples:
        raise ValueError(f"empty real-robot scene-graph stream: {episode_dir}")
    monitor = RelVerifyMonitor.from_spec(
        config.spec_path,
        max_hypotheses=max_hypotheses,
    )
    initial_predicates = samples[0]["predicates"]
    initially_eligible = monitor.initialize(initial_predicates)
    previous_predicates = initial_predicates
    first_violation: dict[str, Any] | None = None
    definitely_completed: set[int] = set()
    possibly_completed: set[int] = set()
    max_hypothesis_count = 1
    effect_event_count = 0

    for sample in samples[1:]:
        report = monitor.update(
            int(sample["frame_idx"]),
            previous_predicates,
            sample["predicates"],
        )
        effect_event_count += len(report.observed_effect_events)
        max_hypothesis_count = max(max_hypothesis_count, report.hypothesis_count)
        if report.has_violation:
            first_violation = report.to_dict()
            break
        definitely_completed = set(report.definitely_completed_step_ids)
        possibly_completed = set(report.possibly_completed_step_ids)
        previous_predicates = sample["predicates"]

    terminal = monitor.finalize(samples[-1]["predicates"])
    if first_violation is None:
        definitely_completed = set(terminal.definitely_completed_step_ids)
        possibly_completed = set(terminal.possibly_completed_step_ids)
    predicted_failure = first_violation is not None or not terminal.conformant
    index = episode_index(episode_dir.name)
    reference_success = index < 10
    union = definitely_completed | human_completed_step_ids
    intersection = definitely_completed & human_completed_step_ids
    progress_iou = 1.0 if not union else len(intersection) / len(union)
    return {
        "task": config.name,
        "episode_id": episode_dir.name,
        "episode_index": index,
        "episode_type": episode_type(episode_dir.name),
        "reference_success": reference_success,
        "predicted_failure": predicted_failure,
        "online_detected": first_violation is not None,
        "first_violation": first_violation,
        "terminal": terminal.to_dict(),
        "initially_eligible_step_ids": initially_eligible,
        "definitely_completed_step_ids": sorted(definitely_completed),
        "possibly_completed_step_ids": sorted(possibly_completed),
        "human_completed_step_ids": sorted(human_completed_step_ids),
        "progress_set_exact_match": definitely_completed == human_completed_step_ids,
        "progress_set_iou": progress_iou,
        "effect_event_count": effect_event_count,
        "max_hypothesis_count": max_hypothesis_count,
        "scene_graph_samples": len(samples),
        "scene_graph_path": str(
            episode_dir
            / (
                "scene_graph.jsonl"
                if (episode_dir / "scene_graph.jsonl").exists()
                else "scene_graph_samples.jsonl"
            )
        ),
        "plan_spec": str(config.spec_path),
    }


def metric_markdown(metrics: dict[str, Any]) -> str:
    return (
        f"{metrics['tp']}/{metrics['failure']} failures detected, "
        f"{metrics['fp']}/{metrics['success']} successful executions flagged, "
        f"Recall {metrics['failure_recall'] * 100:.1f}%, "
        f"FPR {metrics['false_positive_rate'] * 100:.1f}%"
    )


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_simulation(
    *,
    manifest_path: pathlib.Path,
    spec_dir: pathlib.Path,
    output_dir: pathlib.Path,
    max_hypotheses: int,
) -> dict[str, Any]:
    rows = load_jsonl(manifest_path)
    results = [
        evaluate_simulation_episode(
            row,
            spec_dir=spec_dir,
            max_hypotheses=max_hypotheses,
        )
        for row in rows
    ]
    counts = Counts()
    for row, result in zip(rows, results, strict=True):
        counts.add(bool(row["success"]), bool(result["predicted_failure"]))
    by_task = grouped_counts(rows, results, "task_id")
    by_fault = grouped_counts(rows, results, "forced_fault")
    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "episode_results.jsonl", results)
    write_group_csv(output_dir / "by_task.csv", by_task)
    write_group_csv(output_dir / "by_fault.csv", by_fault)
    summary = {
        "num_episodes": len(results),
        "metrics": counts.to_dict(),
        "by_task": by_task,
        "by_fault": by_fault,
        "max_hypothesis_count": max(item["max_hypothesis_count"] for item in results),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def run_real_robot(
    *,
    task_configs: tuple[RealTaskConfig, ...],
    review_workbook: pathlib.Path,
    output_dir: pathlib.Path,
    max_hypotheses: int,
) -> dict[str, Any]:
    human_steps = load_human_steps(review_workbook)
    all_results: list[dict[str, Any]] = []
    task_summaries: dict[str, dict[str, Any]] = {}
    overall_counts = Counts()

    for config in task_configs:
        results = []
        counts = Counts()
        for episode_dir in sorted(path for path in config.scene_graph_root.iterdir() if path.is_dir()):
            index = episode_index(episode_dir.name)
            result = evaluate_real_episode(
                episode_dir,
                config=config,
                human_completed_step_ids=human_steps[config.review_sheet][index],
                max_hypotheses=max_hypotheses,
            )
            results.append(result)
            counts.add(result["reference_success"], result["predicted_failure"])
            overall_counts.add(result["reference_success"], result["predicted_failure"])
        all_results.extend(results)
        psem = sum(item["progress_set_exact_match"] for item in results) / len(results)
        psiou = sum(item["progress_set_iou"] for item in results) / len(results)
        by_type: dict[str, Counts] = {}
        for item in results:
            type_counts = by_type.setdefault(item["episode_type"], Counts())
            type_counts.add(item["reference_success"], item["predicted_failure"])
        task_summaries[config.name] = {
            "num_episodes": len(results),
            "metrics": counts.to_dict(),
            "psem": psem,
            "psiou": psiou,
            "progress_set_mismatches": [
                item["episode_id"]
                for item in results
                if not item["progress_set_exact_match"]
            ],
            "by_type": {
                name: value.to_dict() for name, value in sorted(by_type.items())
            },
            "max_hypothesis_count": max(
                item["max_hypothesis_count"] for item in results
            ),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "episode_results.jsonl", all_results)
    overall_psem = sum(item["progress_set_exact_match"] for item in all_results) / len(all_results)
    overall_psiou = sum(item["progress_set_iou"] for item in all_results) / len(all_results)
    summary = {
        "num_episodes": len(all_results),
        "metrics": overall_counts.to_dict(),
        "psem": overall_psem,
        "psiou": overall_psiou,
        "tasks": task_summaries,
        "review_workbook": str(review_workbook),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate execution-specification consistency verification."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--spec-dir", type=pathlib.Path, default=DEFAULT_SPEC_DIR)
    parser.add_argument("--review-workbook", type=pathlib.Path, default=DEFAULT_REVIEW_WORKBOOK)
    parser.add_argument(
        "--real-task1-root",
        type=pathlib.Path,
        default=REAL_TASKS[0].scene_graph_root,
    )
    parser.add_argument(
        "--real-task2-root",
        type=pathlib.Path,
        default=REAL_TASKS[1].scene_graph_root,
    )
    parser.add_argument("--output-root", type=pathlib.Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--max-hypotheses", type=int, default=10_000)
    args = parser.parse_args()

    output_root = resolve_path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    simulation = run_simulation(
        manifest_path=resolve_path(args.manifest),
        spec_dir=resolve_path(args.spec_dir),
        output_dir=output_root / "simulation",
        max_hypotheses=args.max_hypotheses,
    )
    real_robot = run_real_robot(
        task_configs=(
            RealTaskConfig(
                name=REAL_TASKS[0].name,
                review_sheet=REAL_TASKS[0].review_sheet,
                spec_path=REAL_TASKS[0].spec_path,
                scene_graph_root=resolve_path(args.real_task1_root),
            ),
            RealTaskConfig(
                name=REAL_TASKS[1].name,
                review_sheet=REAL_TASKS[1].review_sheet,
                spec_path=REAL_TASKS[1].spec_path,
                scene_graph_root=resolve_path(args.real_task2_root),
            ),
        ),
        review_workbook=resolve_path(args.review_workbook),
        output_dir=output_root / "real_robot",
        max_hypotheses=args.max_hypotheses,
    )
    summary = {
        "algorithm": "Execution--Specification Consistency Verification",
        "semantics": {
            "initialize": "one empty progress interpretation; P0 identifies eligible dependency-free steps",
            "relevant_events": "signed grounded events in the union of specification effects",
            "update": "retain every legal event-to-step progress interpretation",
            "failure": "no interpretation can accept the relevant event prefix",
            "completion": "at least one interpretation completes every step and satisfies terminal goals",
        },
        "simulation": simulation,
        "real_robot": real_robot,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Execution--Specification Consistency Verification",
        "",
        "## Simulation",
        "",
        metric_markdown(simulation["metrics"]),
        "",
        "## Real Robot",
        "",
        metric_markdown(real_robot["metrics"]),
        "",
        "| Task | Recall | FPR | PSEM | PSIoU |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, task in real_robot["tasks"].items():
        metrics = task["metrics"]
        lines.append(
            f"| {name} | {metrics['failure_recall'] * 100:.1f}% | "
            f"{metrics['false_positive_rate'] * 100:.1f}% | "
            f"{task['psem'] * 100:.1f}% | {task['psiou'] * 100:.1f}% |"
        )
    lines.append(
        f"| Overall | {real_robot['metrics']['failure_recall'] * 100:.1f}% | "
        f"{real_robot['metrics']['false_positive_rate'] * 100:.1f}% | "
        f"{real_robot['psem'] * 100:.1f}% | {real_robot['psiou'] * 100:.1f}% |"
    )
    lines.append("")
    summary_md = "\n".join(lines)
    (output_root / "summary.md").write_text(summary_md, encoding="utf-8")
    print(summary_md)
    print(f"Wrote results to {output_root}")


if __name__ == "__main__":
    main()
