from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from dataclasses import dataclass
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vla_runtime.plan_spec_consistency_monitor import PlanSpecPrefixConsistencyMonitor


DEFAULT_MANIFEST = (
    PACKAGE_ROOT / "data" / "relverify_compact" / "libero10_predicate_traces.jsonl"
)
DEFAULT_DAG_RESULTS = (
    PACKAGE_ROOT / "data" / "relverify_eval" / "simulation" / "episode_results.jsonl"
)
DEFAULT_ROLLOUT_ROOT = PACKAGE_ROOT / "data" / "plan_spec_fault_rollouts" / "libero_10"
DEFAULT_DAG_SPEC_DIR = PACKAGE_ROOT / "plan_specs"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "data" / "prefix_consistency_ablation"

ROLLOUT_NAME_RE = re.compile(
    r"plan_spec_fault_(?P<suite>.+)_task(?P<task>\d+)_ep(?P<episode>\d+)_"
    r"(?P<fault>.+?)_(?P<detected>det|nodet)_"
    r"(?P<status>success|failure|monitor_stop)\.json$"
)


@dataclass
class VariantConfig:
    name: str
    check_preconditions: bool
    check_obligations: bool


@dataclass
class VariantPrediction:
    pred_detected: bool
    online_detected: bool
    terminal_plan_incomplete: bool
    first_detect_step: int | None
    terminal_detect_step: int | None
    violation_count: int
    final_plan_done: bool
    final_hypothesis_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "pred_detected": self.pred_detected,
            "pred_label": "error" if self.pred_detected else "ok",
            "online_detected": self.online_detected,
            "terminal_plan_incomplete": self.terminal_plan_incomplete,
            "first_detect_step": self.first_detect_step,
            "terminal_detect_step": self.terminal_detect_step,
            "violation_count": self.violation_count,
            "final_plan_done": self.final_plan_done,
            "final_hypothesis_count": self.final_hypothesis_count,
        }


@dataclass
class EpisodeResult:
    episode_id: str
    task_id: int
    episode_idx: int
    forced_fault: str
    reference_success: bool
    source_json: str | None
    local_rollout_json: str | None
    dag_plan_spec_path: str | None
    manifest_num_steps: int | None
    rollout_num_steps: int | None
    variants: dict[str, VariantPrediction]
    invalid_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "episode_idx": self.episode_idx,
            "forced_fault": self.forced_fault,
            "reference_success": self.reference_success,
            "source_json": self.source_json,
            "local_rollout_json": self.local_rollout_json,
            "dag_plan_spec_path": self.dag_plan_spec_path,
            "manifest_num_steps": self.manifest_num_steps,
            "rollout_num_steps": self.rollout_num_steps,
            "num_steps_match": (
                self.manifest_num_steps is None
                or self.rollout_num_steps is None
                or self.manifest_num_steps == self.rollout_num_steps
            ),
            "valid_prediction": self.invalid_reason is None,
            "invalid_reason": self.invalid_reason,
            "variants": {
                name: pred.to_dict()
                for name, pred in self.variants.items()
            },
        }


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
    invalid_or_missing: int = 0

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "total": self.total,
            "success": self.success,
            "failure": self.failure,
            "pred_detected": self.pred_detected,
            "err_err": self.err_err,
            "err_ok": self.err_ok,
            "ok_err": self.ok_err,
            "ok_ok": self.ok_ok,
            "invalid_or_missing": self.invalid_or_missing,
            "failure_recall": self.failure_recall,
            "false_positive_rate": self.false_positive_rate,
            "precision": self.precision,
            "accuracy": self.accuracy,
        }


VARIANTS = [
    VariantConfig(
        "strict_prefix_consistency",
        check_preconditions=True,
        check_obligations=True,
    ),
]


def _resolve_path(path: pathlib.Path) -> pathlib.Path:
    if path.is_absolute():
        return path
    for candidate in (
        pathlib.Path.cwd() / path,
        REPO_ROOT / path,
        PACKAGE_ROOT / path,
    ):
        if candidate.exists():
            return candidate
    return REPO_ROOT / path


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


def _final_prediction(row: dict[str, Any]) -> bool:
    if "predicted_failure" in row:
        return bool(row["predicted_failure"])
    return _manifest_prediction(row)


def _rollout_key_from_name(path: pathlib.Path) -> tuple[int, int, str, bool, bool] | None:
    match = ROLLOUT_NAME_RE.match(path.name)
    if match is None:
        return None
    return (
        int(match.group("task")),
        int(match.group("episode")),
        match.group("fault"),
        match.group("detected") == "det",
        match.group("status") == "success",
    )


def _build_rollout_index(rollout_root: pathlib.Path) -> dict[tuple[int, int, str, bool, bool], pathlib.Path]:
    index: dict[tuple[int, int, str, bool, bool], pathlib.Path] = {}
    duplicates: list[tuple[tuple[int, int, str, bool, bool], pathlib.Path, pathlib.Path]] = []
    for path in sorted(rollout_root.rglob("*.json")):
        key = _rollout_key_from_name(path)
        if key is None:
            continue
        if key in index:
            duplicates.append((key, index[key], path))
            continue
        index[key] = path
    if duplicates:
        key, first, second = duplicates[0]
        raise ValueError(f"duplicate rollout key {key}: {first} and {second}")
    return index


def _dag_spec_path(dag_spec_dir: pathlib.Path, task_id: int) -> pathlib.Path:
    return dag_spec_dir / f"libero_10_task{task_id}_plan_dag_gpt55.json"


def _parse_source_root_map(value: str) -> tuple[pathlib.Path, pathlib.Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("source root map must be FROM=TO")
    src, dst = value.split("=", 1)
    return pathlib.Path(src.strip()), _resolve_path(pathlib.Path(dst.strip()))


def _path_is_relative_to(path: pathlib.Path, root: pathlib.Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _resolve_source_rollout_path(
    source_json: str | None,
    source_root_maps: list[tuple[pathlib.Path, pathlib.Path]],
) -> pathlib.Path | None:
    if not source_json:
        return None
    source_path = _resolve_path(pathlib.Path(source_json))
    if source_path.exists():
        return source_path
    for src_root, dst_root in source_root_maps:
        if not _path_is_relative_to(source_path, src_root):
            continue
        candidate = dst_root / source_path.relative_to(src_root)
        if candidate.exists():
            return candidate
    return None


def _empty_prediction() -> VariantPrediction:
    return VariantPrediction(
        pred_detected=False,
        online_detected=False,
        terminal_plan_incomplete=False,
        first_detect_step=None,
        terminal_detect_step=None,
        violation_count=0,
        final_plan_done=False,
        final_hypothesis_count=0,
    )


def _evaluate_variant(
    *,
    config: VariantConfig,
    plan_path: pathlib.Path,
    trajectory: list[dict[str, Any]],
    max_hypotheses: int,
) -> VariantPrediction:
    monitor = PlanSpecPrefixConsistencyMonitor.from_spec(
        plan_path,
        check_preconditions=config.check_preconditions,
        check_obligations=config.check_obligations,
        max_hypotheses=max_hypotheses,
    )
    prev_sg = None
    last_report = None
    last_step = None
    first_detect_step = None
    violation_count = 0

    for item in trajectory:
        current_sg = item["sg"]
        step_idx = int(item.get("step", 0))
        if prev_sg is None:
            report = monitor.step(step_idx, current_sg, current_sg)
        else:
            report = monitor.step(step_idx, current_sg, prev_sg)
        if report.has_violation and first_detect_step is None:
            first_detect_step = step_idx
        violation_count += len(report.violations)
        prev_sg = current_sg
        last_report = report
        last_step = step_idx

    if prev_sg is None or last_step is None:
        return _empty_prediction()

    final_report = monitor.step(last_step + 1, prev_sg, prev_sg)
    if final_report.has_violation and first_detect_step is None:
        first_detect_step = last_step + 1
    violation_count += len(final_report.violations)
    last_report = final_report

    online_detected = first_detect_step is not None
    terminal_plan_incomplete = not bool(last_report.done)
    pred_detected = online_detected or terminal_plan_incomplete
    return VariantPrediction(
        pred_detected=pred_detected,
        online_detected=online_detected,
        terminal_plan_incomplete=terminal_plan_incomplete,
        first_detect_step=first_detect_step,
        terminal_detect_step=last_step if terminal_plan_incomplete else None,
        violation_count=violation_count,
        final_plan_done=bool(last_report.done),
        final_hypothesis_count=int(last_report.hypothesis_count),
    )


def _evaluate_episode(
    *,
    manifest_row: dict[str, Any],
    rollout_path: pathlib.Path | None,
    plan_path: pathlib.Path | None,
    max_hypotheses: int,
) -> EpisodeResult:
    episode_id = str(manifest_row["episode_id"])
    task_id = int(manifest_row["task_id"])
    episode_idx = int(manifest_row["episode_idx"])
    forced_fault = str(manifest_row.get("forced_fault") or "unknown")
    manifest_num_steps = (
        int(manifest_row["num_steps"])
        if manifest_row.get("num_steps") is not None
        else None
    )

    base = {
        "episode_id": episode_id,
        "task_id": task_id,
        "episode_idx": episode_idx,
        "forced_fault": forced_fault,
        "reference_success": bool(manifest_row["success"]),
        "source_json": manifest_row.get("source_json"),
        "local_rollout_json": str(rollout_path) if rollout_path else None,
        "dag_plan_spec_path": str(plan_path) if plan_path else None,
        "manifest_num_steps": manifest_num_steps,
        "rollout_num_steps": None,
    }

    if plan_path is None or not plan_path.exists():
        return EpisodeResult(
            **base,
            variants={config.name: _empty_prediction() for config in VARIANTS},
            invalid_reason="missing_dag_plan_spec",
        )

    if manifest_row.get("predicate_states") is not None:
        trajectory = [
            {"step": int(item["step"]), "sg": list(item["predicates"])}
            for item in manifest_row["predicate_states"]
        ]
        rollout_num_steps = int(manifest_row.get("num_control_steps", len(trajectory)))
    elif rollout_path is None:
        return EpisodeResult(
            **base,
            variants={config.name: _empty_prediction() for config in VARIANTS},
            invalid_reason="missing_rollout_json",
        )
    else:
        assert rollout_path is not None
        payload = json.loads(rollout_path.read_text())
        rollout_num_steps = (
            int(payload["num_steps"])
            if payload.get("num_steps") is not None
            else None
        )
        trajectory = [item for item in payload.get("trajectory") or [] if "sg" in item]
    if not trajectory:
        return EpisodeResult(
            **{**base, "rollout_num_steps": rollout_num_steps},
            variants={config.name: _empty_prediction() for config in VARIANTS},
            invalid_reason="empty_scene_graph_trajectory",
        )

    variants = {
        config.name: _evaluate_variant(
            config=config,
            plan_path=plan_path,
            trajectory=trajectory,
            max_hypotheses=max_hypotheses,
        )
        for config in VARIANTS
    }
    return EpisodeResult(
        **{**base, "rollout_num_steps": rollout_num_steps},
        variants=variants,
    )


def _compute_metrics(
    method: str,
    manifest_rows: list[dict[str, Any]],
    predictions: dict[str, bool],
    invalid_by_episode: set[str] | None = None,
) -> MetricRow:
    invalid_by_episode = invalid_by_episode or set()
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
        invalid_or_missing=len(invalid_by_episode),
    )


def _group_metrics(
    manifest_rows: list[dict[str, Any]],
    predictions: dict[str, bool],
    key_name: str,
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in manifest_rows:
        key = str(row.get(key_name, "unknown"))
        if key_name == "task_id":
            key = f"task{int(row[key_name]):02d}"
        grouped.setdefault(key, []).append(row)
    return {
        key: _compute_metrics(key, rows, predictions).to_dict()
        for key, rows in sorted(grouped.items())
    }


def _markdown_table(rows: list[MetricRow]) -> str:
    lines = [
        "| Method | N | Succ | Fail | Pred Err | TP | FN | FP | TN | Failure Recall | FPR | Precision | Accuracy | Invalid |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row.method} | {row.total} | {row.success} | {row.failure} | "
            f"{row.pred_detected} | {row.err_err} | {row.err_ok} | "
            f"{row.ok_err} | {row.ok_ok} | {_pct(row.failure_recall)} | "
            f"{_pct(row.false_positive_rate)} | {_pct(row.precision)} | "
            f"{_pct(row.accuracy)} | {row.invalid_or_missing} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run prefix-consistency PlanSpec ablations."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--dag-results", type=pathlib.Path, default=DEFAULT_DAG_RESULTS)
    parser.add_argument("--rollout-root", type=pathlib.Path, default=DEFAULT_ROLLOUT_ROOT)
    parser.add_argument("--dag-spec-dir", type=pathlib.Path, default=DEFAULT_DAG_SPEC_DIR)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--source-root-map",
        action="append",
        default=[],
        type=_parse_source_root_map,
        metavar="FROM=TO",
    )
    parser.add_argument("--allow-rollout-index-fallback", action="store_true")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--max-hypotheses", type=int, default=256)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    manifest_path = _resolve_path(args.manifest)
    dag_results_path = _resolve_path(args.dag_results)
    rollout_root = _resolve_path(args.rollout_root)
    dag_spec_dir = _resolve_path(args.dag_spec_dir)
    output_dir = _resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_rows = _load_jsonl(manifest_path)
    if args.max_episodes is not None:
        manifest_rows = manifest_rows[: args.max_episodes]
    if not manifest_rows:
        raise SystemExit(f"no manifest rows found: {manifest_path}")

    rollout_index = (
        _build_rollout_index(rollout_root)
        if args.allow_rollout_index_fallback
        else {}
    )

    results: list[EpisodeResult] = []
    for row in manifest_rows:
        task_id = int(row["task_id"])
        episode_idx = int(row["episode_idx"])
        forced_fault = str(row.get("forced_fault") or "unknown")
        rollout_path = _resolve_source_rollout_path(row.get("source_json"), args.source_root_map)
        if rollout_path is None and args.allow_rollout_index_fallback:
            rollout_path = rollout_index.get(
                (
                    task_id,
                    episode_idx,
                    forced_fault,
                    bool(row.get("detected")),
                    bool(row.get("success")),
                )
            )
        results.append(
            _evaluate_episode(
                manifest_row=row,
                rollout_path=rollout_path,
                plan_path=_dag_spec_path(dag_spec_dir, task_id),
                max_hypotheses=args.max_hypotheses,
            )
        )

    invalid = {item.episode_id for item in results if item.invalid_reason}
    num_step_mismatches = {
        item.episode_id
        for item in results
        if item.manifest_num_steps is not None
        and item.rollout_num_steps is not None
        and item.manifest_num_steps != item.rollout_num_steps
    }
    if args.strict and (invalid or num_step_mismatches):
        if invalid:
            sample = next(item for item in results if item.invalid_reason)
            raise SystemExit(f"invalid ablation result: {sample.episode_id}: {sample.invalid_reason}")
        episode_id = next(iter(num_step_mismatches))
        raise SystemExit(f"rollout num_steps mismatch for {episode_id}")

    dag_predictions = {
        str(row["episode_id"]): _final_prediction(row)
        for row in _load_jsonl(dag_results_path)
    }
    metric_rows = [
        _compute_metrics("DAG specification", manifest_rows, dag_predictions),
    ]
    by_variant_predictions: dict[str, dict[str, bool]] = {}
    for config in VARIANTS:
        predictions = {
            item.episode_id: item.variants[config.name].pred_detected
            for item in results
        }
        by_variant_predictions[config.name] = predictions
        metric_rows.append(
            _compute_metrics(config.name, manifest_rows, predictions, invalid)
        )

    predictions_path = output_dir / "prefix_consistency_predictions.jsonl"
    with predictions_path.open("w", encoding="utf-8") as f:
        for item in results:
            f.write(json.dumps(item.to_dict(), ensure_ascii=False) + "\n")

    summary = {
        "manifest": str(manifest_path),
        "dag_results": str(dag_results_path),
        "rollout_root": str(rollout_root),
        "dag_spec_dir": str(dag_spec_dir),
        "source_root_maps": [
            {"from": str(src), "to": str(dst)}
            for src, dst in args.source_root_map
        ],
        "allow_rollout_index_fallback": bool(args.allow_rollout_index_fallback),
        "max_hypotheses": args.max_hypotheses,
        "num_manifest_rows": len(manifest_rows),
        "num_rollout_index_rows": len(rollout_index),
        "num_invalid_or_missing": len(invalid),
        "num_step_mismatches": len(num_step_mismatches),
        "metrics": [row.to_dict() for row in metric_rows],
        "by_task": {
            name: _group_metrics(manifest_rows, preds, "task_id")
            for name, preds in by_variant_predictions.items()
        },
        "by_fault": {
            name: _group_metrics(manifest_rows, preds, "forced_fault")
            for name, preds in by_variant_predictions.items()
        },
        "outputs": {
            "predictions_jsonl": str(predictions_path),
            "summary_json": str(output_dir / "summary.json"),
            "summary_md": str(output_dir / "summary.md"),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    table = _markdown_table(metric_rows)
    details = [
        "# Prefix-Consistency PlanSpec Ablation",
        "",
        table,
        "",
        f"- Manifest: `{manifest_path}`",
        f"- Rollout root: `{rollout_root}`",
        f"- DAG spec dir: `{dag_spec_dir}`",
        f"- Source root maps: `{args.source_root_map}`",
        f"- Rollout index fallback: `{bool(args.allow_rollout_index_fallback)}`",
        f"- Invalid/missing episodes: `{len(invalid)}`",
        f"- Num-step mismatches: `{len(num_step_mismatches)}`",
        "",
    ]
    (output_dir / "summary.md").write_text("\n".join(details), encoding="utf-8")

    print(table)
    print()
    if invalid:
        print(f"[warn] invalid/missing episodes: {len(invalid)}")
    if num_step_mismatches:
        print(
            "[warn] rollout num_steps mismatches: "
            f"{len(num_step_mismatches)}. This usually means the rollout JSONs "
            "do not match the manifest exactly."
        )
    print(f"Wrote: {predictions_path}")
    print(f"Wrote: {output_dir / 'summary.json'}")
    print(f"Wrote: {output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
