from __future__ import annotations

import argparse
import json
import pathlib
from dataclasses import dataclass
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PACKAGE_ROOT / "data" / "relverify_compact" / "libero10_predicate_traces.jsonl"
DEFAULT_METADATA_DIR = PACKAGE_ROOT / "metadata"
DEFAULT_RELVERIFY_RESULTS = (
    PACKAGE_ROOT
    / "data"
    / "relverify_eval"
    / "simulation"
    / "episode_results.jsonl"
)

DEFAULT_RESULT_FILES: list[tuple[str, str]] = [
    ("Qwen3-VL", "qwen_full_video_results.jsonl"),
    ("RoboFAC", "robofac_full_video_vqa_results.jsonl"),
    ("SAFE", "safe_results.jsonl"),
    ("STAC", "stac_results.jsonl"),
    ("Spec+Event-LLM", "llm_planspec_event_stream_gpt41_results.jsonl"),
    ("REFLECT-Adapted", "reflect_goal_llm_gpt41_results.jsonl"),
    ("Guardian-Endpoint", "guardian_adapt_results.jsonl"),
]


@dataclass
class MetricRow:
    method: str
    total: int
    success: int
    failure: int
    pred_detected: int
    err_err: int
    err_ok: int
    ok_err: int
    ok_ok: int
    result_rows: int = 0
    valid_episode_outputs: int = 0
    invalid_or_missing_outputs: int = 0

    @property
    def failure_recall(self) -> float:
        return _ratio(self.err_err, self.failure)

    @property
    def false_positive_rate(self) -> float:
        return _ratio(self.ok_err, self.success)

    @property
    def precision(self) -> float:
        return _ratio(self.err_err, self.pred_detected)

    @property
    def accuracy(self) -> float:
        return _ratio(self.err_err + self.ok_ok, self.total)


def _resolve_path(path: pathlib.Path) -> pathlib.Path:
    if path.is_absolute():
        return path
    cwd_candidate = pathlib.Path.cwd() / path
    repo_candidate = PACKAGE_ROOT.parent / path
    package_candidate = PACKAGE_ROOT / path
    if path.parts and path.parts[0] == PACKAGE_ROOT.name:
        return repo_candidate
    for candidate in (cwd_candidate, package_candidate, repo_candidate):
        if candidate.exists():
            return candidate
    return package_candidate


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON in {path}:{line_no}: {exc}") from exc
    return rows


def _ratio(numer: int, denom: int) -> float:
    return 0.0 if denom == 0 else numer / denom


def _pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _manifest_prediction(row: dict[str, Any]) -> bool:
    if "detected" in row:
        return bool(row["detected"])
    return bool(row.get("online_detected")) or bool(row.get("terminal_plan_incomplete"))


def _result_prediction(row: dict[str, Any]) -> bool:
    if "predicted_failure" in row:
        return bool(row["predicted_failure"])
    if "pred_detected" in row:
        return bool(row["pred_detected"])
    return row.get("pred_label") == "error"


def _baseline_predictions(
    manifest_rows: list[dict[str, Any]], result_path: pathlib.Path
) -> tuple[dict[str, bool], int, int, int]:
    rows = _load_jsonl(result_path)
    valid_by_episode: dict[str, bool] = {}
    seen_episodes: set[str] = set()

    for row in rows:
        episode_id = row.get("episode_id")
        if not episode_id:
            continue
        seen_episodes.add(str(episode_id))
        if row.get("valid_prediction") is False:
            continue
        valid_by_episode[str(episode_id)] = _result_prediction(row)

    predictions: dict[str, bool] = {}
    invalid_or_missing = 0
    for manifest_row in manifest_rows:
        episode_id = str(manifest_row["episode_id"])
        if episode_id in valid_by_episode:
            predictions[episode_id] = valid_by_episode[episode_id]
        else:
            # Invalid output, runtime error, or missing output counts as "not detected".
            predictions[episode_id] = False
            invalid_or_missing += 1

    return predictions, len(rows), len(valid_by_episode), invalid_or_missing


def _compute_metrics(
    method: str,
    manifest_rows: list[dict[str, Any]],
    predictions: dict[str, bool],
    *,
    result_rows: int = 0,
    valid_episode_outputs: int = 0,
    invalid_or_missing_outputs: int = 0,
) -> MetricRow:
    total = success = failure = pred_detected = 0
    err_err = err_ok = ok_err = ok_ok = 0

    for row in manifest_rows:
        episode_id = str(row["episode_id"])
        reference_success = bool(row["success"])
        detected = bool(predictions.get(episode_id, False))

        total += 1
        success += int(reference_success)
        failure += int(not reference_success)
        pred_detected += int(detected)

        if not reference_success and detected:
            err_err += 1
        elif not reference_success and not detected:
            err_ok += 1
        elif reference_success and detected:
            ok_err += 1
        else:
            ok_ok += 1

    return MetricRow(
        method=method,
        total=total,
        success=success,
        failure=failure,
        pred_detected=pred_detected,
        err_err=err_err,
        err_ok=err_ok,
        ok_err=ok_err,
        ok_ok=ok_ok,
        result_rows=result_rows,
        valid_episode_outputs=valid_episode_outputs,
        invalid_or_missing_outputs=invalid_or_missing_outputs,
    )


def _parse_extra_result(value: str) -> tuple[str, pathlib.Path]:
    if "=" not in value:
        path = pathlib.Path(value)
        return path.stem, path
    name, path = value.split("=", 1)
    name = name.strip()
    if not name:
        raise argparse.ArgumentTypeError("extra result name cannot be empty")
    return name, pathlib.Path(path.strip())


def _print_metrics(rows: list[MetricRow]) -> None:
    print("| Method | Failure Recall | False Positive Rate | Precision | Accuracy |")
    print("|---|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row.method} | {_pct(row.failure_recall)} | "
            f"{_pct(row.false_positive_rate)} | {_pct(row.precision)} | "
            f"{_pct(row.accuracy)} |"
        )


def _print_counts(rows: list[MetricRow]) -> None:
    print()
    print(
        "| Method | N | succ | unsucc | pred_det | err->err | err->ok | "
        "ok->err | ok->ok | invalid/missing |"
    )
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        print(
            f"| {row.method} | {row.total} | {row.success} | {row.failure} | "
            f"{row.pred_detected} | {row.err_err} | {row.err_ok} | "
            f"{row.ok_err} | {row.ok_ok} | {row.invalid_or_missing_outputs} |"
        )


def _write_json(path: pathlib.Path, rows: list[MetricRow]) -> None:
    payload = []
    for row in rows:
        payload.append(
            {
                "method": row.method,
                "total": row.total,
                "success": row.success,
                "failure": row.failure,
                "pred_detected": row.pred_detected,
                "err_err": row.err_err,
                "err_ok": row.err_ok,
                "ok_err": row.ok_err,
                "ok_ok": row.ok_ok,
                "invalid_or_missing_outputs": row.invalid_or_missing_outputs,
                "failure_recall": row.failure_recall,
                "false_positive_rate": row.false_positive_rate,
                "precision": row.precision,
                "accuracy": row.accuracy,
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compute detector metrics on the frozen manifest. Invalid, runtime-error, "
            "or missing baseline outputs are counted as pred ok."
        )
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--metadata-dir", type=pathlib.Path, default=DEFAULT_METADATA_DIR)
    parser.add_argument(
        "--relverify-results",
        type=pathlib.Path,
        default=DEFAULT_RELVERIFY_RESULTS,
        help="Final per-episode RelVerify predictions used for the paper.",
    )
    parser.add_argument(
        "--extra-result",
        action="append",
        default=[],
        type=_parse_extra_result,
        metavar="NAME=PATH",
        help="Additional baseline JSONL result file. Can be passed multiple times.",
    )
    parser.add_argument(
        "--no-default-results",
        action="store_true",
        help="Only evaluate PlanSpec and --extra-result files.",
    )
    parser.add_argument(
        "--counts",
        action="store_true",
        help="Also print confusion counts and invalid/missing output counts.",
    )
    parser.add_argument("--output-json", type=pathlib.Path, help="Optional JSON summary output path.")
    args = parser.parse_args()

    manifest_path = _resolve_path(args.manifest)
    metadata_dir = _resolve_path(args.metadata_dir)
    manifest_rows = _load_jsonl(manifest_path)
    if not manifest_rows:
        raise SystemExit(f"no manifest rows found in {manifest_path}")

    rows: list[MetricRow] = []
    relverify_path = _resolve_path(args.relverify_results)
    if relverify_path.exists():
        plan_predictions, result_rows, valid_outputs, invalid_or_missing = (
            _baseline_predictions(manifest_rows, relverify_path)
        )
        rows.append(
            _compute_metrics(
                "RelVerify (ours)",
                manifest_rows,
                plan_predictions,
                result_rows=result_rows,
                valid_episode_outputs=valid_outputs,
                invalid_or_missing_outputs=invalid_or_missing,
            )
        )
    else:
        raise SystemExit(
            "missing final RelVerify per-episode predictions: "
            f"{relverify_path}. Run run_execution_spec_consistency_eval.py first."
        )

    result_specs: list[tuple[str, pathlib.Path]] = []
    if not args.no_default_results:
        result_specs.extend((name, metadata_dir / filename) for name, filename in DEFAULT_RESULT_FILES)
    result_specs.extend(args.extra_result)

    for method, raw_path in result_specs:
        result_path = _resolve_path(raw_path)
        if not result_path.exists():
            print(f"[warn] missing result file for {method}: {result_path}")
            continue
        predictions, result_rows, valid_outputs, invalid_or_missing = _baseline_predictions(
            manifest_rows, result_path
        )
        rows.append(
            _compute_metrics(
                method,
                manifest_rows,
                predictions,
                result_rows=result_rows,
                valid_episode_outputs=valid_outputs,
                invalid_or_missing_outputs=invalid_or_missing,
            )
        )

    _print_metrics(rows)
    if args.counts:
        _print_counts(rows)
    if args.output_json:
        _write_json(_resolve_path(args.output_json), rows)


if __name__ == "__main__":
    main()
