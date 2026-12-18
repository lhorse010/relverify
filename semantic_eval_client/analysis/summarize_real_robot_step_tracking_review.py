#!/usr/bin/env python3
"""Summarize human-verified real-robot step-tracking results."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from openpyxl import load_workbook


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    REPO_ROOT
    / "semantic_eval_client"
    / "data"
    / "step_tracking_human_review"
    / "real_robot_review.xlsx"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--results", type=Path,
        default=REPO_ROOT / "semantic_eval_client/data/relverify_eval/real_robot/episode_results.jsonl",
        help="Final verifier outputs to compare with the human annotations.",
    )
    parser.add_argument("--workbook-only", action="store_true",
                        help="Compare the workbook columns F and G for inspection only.")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--blank-human",
        choices=["empty", "skip"],
        default="empty",
        help="Treat a blank human cell as an empty completed-step set or skip it.",
    )
    return parser.parse_args()


def parse_step_ids(value: Any) -> set[int]:
    if value is None or not str(value).strip():
        return set()
    text = str(value).strip()
    if text.lower() in {"none", "no", "empty", "n/a"}:
        return set()
    if re.fullmatch(r"\s*\d+(?:\s*,\s*\d+)*\s*", text):
        return {int(item.strip()) for item in text.split(",")}
    step_ids = {
        int(match.group(1))
        for line in text.splitlines()
        if (match := re.match(r"\s*(\d+)\s*:", line)) is not None
    }
    if not step_ids:
        raise ValueError(f"cannot parse completed step IDs from cell: {text!r}")
    return step_ids


def parse_step_names(value: Any) -> dict[int, str]:
    names: dict[int, str] = {}
    for line in str(value or "").splitlines():
        match = re.match(r"\s*(\d+)\s*:\s*(.+?)\s*$", line)
        if match is not None:
            names[int(match.group(1))] = match.group(2)
    return names


def safe_divide(numerator: float, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def metric_row(
    name: str,
    *,
    episodes: int,
    exact_matches: int,
    progress_set_iou_sum: float,
    tp: int,
    fp: int,
    fn: int,
    tn: int,
) -> dict[str, Any]:
    return {
        "scope": name,
        "episodes": episodes,
        "exact_set_matches": exact_matches,
        "exact_set_match_rate": safe_divide(exact_matches, episodes),
        "progress_set_iou_sum": progress_set_iou_sum,
        "progress_set_iou": safe_divide(progress_set_iou_sum, episodes),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": safe_divide(tp, tp + fp),
        "recall": safe_divide(tp, tp + fn),
    }


def summarize_sheet(sheet, *, blank_human: str, predictions: dict[str, set[int]] | None) -> dict[str, Any]:
    header = {cell.value: index for index, cell in enumerate(sheet[1], start=1)}
    required = {
        "review_id",
        "all_plan_steps",
        "monitor_completed_steps",
        "human_completed_steps",
    }
    if predictions is not None:
        required.add("video_path")
    missing = required - set(header)
    if missing:
        raise ValueError(f"sheet {sheet.title} is missing columns: {sorted(missing)}")

    episodes = 0
    exact_matches = 0
    progress_set_iou_sum = 0.0
    tp = fp = fn = tn = 0
    step_counts: dict[int, dict[str, int]] = defaultdict(
        lambda: {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    )
    step_names: dict[int, str] = {}
    episode_rows: list[dict[str, Any]] = []

    for row_index in range(2, sheet.max_row + 1):
        human_value = sheet.cell(row_index, header["human_completed_steps"]).value
        if blank_human == "skip" and (human_value is None or not str(human_value).strip()):
            continue
        all_names = parse_step_names(sheet.cell(row_index, header["all_plan_steps"]).value)
        all_ids = set(all_names)
        recorded_ids = parse_step_ids(
            sheet.cell(row_index, header["monitor_completed_steps"]).value
        )
        monitor_ids = recorded_ids
        if predictions is not None:
            # The episode directory is the stable key in the recorded path.
            path = Path(sheet.cell(row_index, header["video_path"]).value)
            episode_id = path.parents[1].name
            if episode_id not in predictions:
                raise ValueError(f"Missing prediction or duplicate review for {episode_id}")
            monitor_ids = predictions.pop(episode_id)
        human_ids = parse_step_ids(human_value)
        if not monitor_ids <= all_ids:
            raise ValueError(
                f"{sheet.title} row {row_index}: unknown monitor IDs "
                f"{sorted(monitor_ids - all_ids)}"
            )
        if not human_ids <= all_ids:
            raise ValueError(
                f"{sheet.title} row {row_index}: unknown human IDs "
                f"{sorted(human_ids - all_ids)}"
            )
        step_names.update(all_names)
        row_tp = len(monitor_ids & human_ids)
        row_fp = len(monitor_ids - human_ids)
        row_fn = len(human_ids - monitor_ids)
        row_tn = len(all_ids - (monitor_ids | human_ids))
        union = monitor_ids | human_ids
        row_progress_set_iou = (
            len(monitor_ids & human_ids) / len(union)
            if union
            else 1.0
        )
        episodes += 1
        exact_matches += int(monitor_ids == human_ids)
        progress_set_iou_sum += row_progress_set_iou
        tp += row_tp
        fp += row_fp
        fn += row_fn
        tn += row_tn
        for step_id in all_ids:
            if step_id in monitor_ids and step_id in human_ids:
                cell = "tp"
            elif step_id in monitor_ids:
                cell = "fp"
            elif step_id in human_ids:
                cell = "fn"
            else:
                cell = "tn"
            step_counts[step_id][cell] += 1
        episode_rows.append({
            "sheet": sheet.title,
            "review_id": sheet.cell(row_index, header["review_id"]).value,
            "workbook_monitor_step_ids": ",".join(map(str, sorted(recorded_ids))),
            "monitor_step_ids": ",".join(str(value) for value in sorted(monitor_ids)),
            "human_step_ids": ",".join(str(value) for value in sorted(human_ids)),
            "exact_set_match": monitor_ids == human_ids,
            "progress_set_iou": row_progress_set_iou,
            "tp": row_tp,
            "fp": row_fp,
            "fn": row_fn,
        })

    per_step = []
    for step_id in sorted(step_counts):
        counts = step_counts[step_id]
        per_step.append({
            "scope": sheet.title,
            "step_id": step_id,
            "step_name": step_names.get(step_id, f"step_{step_id}"),
            **counts,
            "precision": safe_divide(counts["tp"], counts["tp"] + counts["fp"]),
            "recall": safe_divide(counts["tp"], counts["tp"] + counts["fn"]),
        })
    return {
        "summary": metric_row(
            sheet.title,
            episodes=episodes,
            exact_matches=exact_matches,
            progress_set_iou_sum=progress_set_iou_sum,
            tp=tp,
            fp=fp,
            fn=fn,
            tn=tn,
        ),
        "per_step": per_step,
        "episodes": episode_rows,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def percent(value: float | None) -> str:
    return "N/A" if value is None else f"{100.0 * value:.1f}%"


def write_markdown(path: Path, summary_rows: list[dict[str, Any]]) -> None:
    lines = [
        "# Real-Robot Step-Tracking Results",
        "",
        "| Scope | Episodes | Step TP | Step FP | Step FN | Step precision | Step recall | PSEM | PSIoU |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            f"| {row['scope']} | {row['episodes']} | {row['tp']} | {row['fp']} | "
            f"{row['fn']} | {percent(row['precision'])} | {percent(row['recall'])} | "
            f"{row['exact_set_matches']}/{row['episodes']} "
            f"({percent(row['exact_set_match_rate'])}) | "
            f"{percent(row['progress_set_iou'])} |"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = args.input.expanduser().resolve()
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else REPO_ROOT / "outputs" / ("workbook_only" if args.workbook_only else "real_robot_review")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    workbook = load_workbook(input_path, data_only=True)
    predictions = None
    if not args.workbook_only:
        predictions = {}
        for line in args.results.read_text(encoding="utf-8").splitlines():
            result = json.loads(line)
            key = result["episode_id"]
            if key in predictions:
                raise ValueError(f"Duplicate prediction for {key}")
            predictions[key] = set(result["definitely_completed_step_ids"])
    else:
        print("Comparing workbook columns F and G without loading the prediction file.")
    sheet_results = [
        summarize_sheet(workbook[sheet_name], blank_human=args.blank_human, predictions=predictions)
        for sheet_name in workbook.sheetnames
    ]
    if predictions and args.blank_human == "empty":
        raise ValueError(f"{len(predictions)} predictions without review rows")
    summary_rows = [result["summary"] for result in sheet_results]
    overall = metric_row(
        "overall",
        episodes=sum(row["episodes"] for row in summary_rows),
        exact_matches=sum(row["exact_set_matches"] for row in summary_rows),
        progress_set_iou_sum=sum(
            row["progress_set_iou_sum"] for row in summary_rows
        ),
        tp=sum(row["tp"] for row in summary_rows),
        fp=sum(row["fp"] for row in summary_rows),
        fn=sum(row["fn"] for row in summary_rows),
        tn=sum(row["tn"] for row in summary_rows),
    )
    summary_rows.append(overall)
    per_step_rows = [row for result in sheet_results for row in result["per_step"]]
    episode_rows = [row for result in sheet_results for row in result["episodes"]]

    payload = {
        "input": str(input_path),
        "prediction_source": "workbook column F" if args.workbook_only else str(args.results),
        "blank_human": args.blank_human,
        "summary": summary_rows,
        "per_step": per_step_rows,
    }
    (output_dir / "real_robot_step_tracking_metrics.json").write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )
    write_csv(output_dir / "real_robot_step_tracking_summary.csv", summary_rows)
    write_csv(output_dir / "real_robot_step_tracking_per_step.csv", per_step_rows)
    write_csv(output_dir / "real_robot_step_tracking_per_episode.csv", episode_rows)
    write_markdown(output_dir / "real_robot_step_tracking_summary.md", summary_rows)

    for row in summary_rows:
        print(
            f"{row['scope']}: episodes={row['episodes']} tp={row['tp']} "
            f"fp={row['fp']} fn={row['fn']} step_precision={percent(row['precision'])} "
            f"step_recall={percent(row['recall'])} "
            f"psem={percent(row['exact_set_match_rate'])} "
            f"psiou={percent(row['progress_set_iou'])}"
        )


if __name__ == "__main__":
    main()
