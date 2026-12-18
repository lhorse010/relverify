from __future__ import annotations

import argparse
import csv
import json
import os
import pathlib
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semantic_eval_client.analysis.run_effect_hypothesis_monitor import Counts, load_jsonl
from vla_runtime.plan_spec_monitor import _predicate_set
from semantic_eval_client.plan_spec.generate_dag_plan_spec_prompt import (
    plan_spec_json_schema,
    validate_plan_spec,
)
from vla_runtime.relverify_monitor import RelVerifyMonitor


DEFAULT_MANIFEST = PACKAGE_ROOT / "data" / "relverify_compact" / "libero10_predicate_traces.jsonl"
DEFAULT_PROMPT_DIR = PACKAGE_ROOT / "data" / "plan_spec_generation"
DEFAULT_OUTPUT_DIR = PACKAGE_ROOT / "data" / "openrouter_planspec_model_experiment"
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


DEFAULT_MODELS = {
    "gpt41": "openai/gpt-4.1",
    "gpt41mini": "openai/gpt-4.1-mini",
    "claude": "anthropic/claude-sonnet-4",
    "gemini": "google/gemini-2.5-pro",
}

STRICT_GRIPPER_STATE_INSTRUCTION = """

## Additional Current-Method Constraint

Do not use state(gripper, open), state(gripper, closed), or any other
state(gripper, value) predicate anywhere in the specification. Gripper
open/closed is a low-level resource state and is not part of the task-semantic
PlanSpec. Use grasped(gripper, obj) and -grasped(gripper, obj) for holding and
release semantics.
"""


@dataclass
class SpecResult:
    model_key: str
    model_id: str
    task_id: int
    prompt_path: str
    spec_path: str | None
    raw_path: str | None
    valid: bool
    errors: list[str]
    latency_sec: float | None
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "model_id": self.model_id,
            "task_id": self.task_id,
            "prompt_path": self.prompt_path,
            "spec_path": self.spec_path,
            "raw_path": self.raw_path,
            "valid": self.valid,
            "errors": " | ".join(self.errors),
            "latency_sec": self.latency_sec,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "attempts": self.attempts,
        }


def resolve_path(path: pathlib.Path) -> pathlib.Path:
    if path.is_absolute():
        return path
    for candidate in (pathlib.Path.cwd() / path, REPO_ROOT / path, PACKAGE_ROOT / path):
        if candidate.exists():
            return candidate
    return REPO_ROOT / path


def model_tag(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", model_id).strip("_").lower()


def dump_json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


def strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def bundle_with_validation_feedback(
    bundle: dict[str, Any],
    errors: list[str],
) -> dict[str, Any]:
    updated = dict(bundle)
    feedback = "\n".join(f"- {error}" for error in errors[:20])
    updated["user"] = (
        str(bundle["user"])
        + "\n\n## Previous Output Validation Errors\n\n"
        + feedback
        + "\n\nRegenerate the PlanSpec JSON from scratch. The dependency graph must be a DAG, "
        "all step ids must be contiguous, all predicates and arguments must satisfy the schema, "
        "and the output must be pure JSON only."
    )
    return updated


def load_prompt_bundle(
    prompt_dir: pathlib.Path,
    task_id: int,
) -> tuple[pathlib.Path, dict[str, Any]]:
    path = prompt_dir / f"task{task_id}" / "dag_gpt55_plan_prompt.json"
    if not path.exists():
        raise FileNotFoundError(f"missing prompt bundle: {path}")
    bundle = json.loads(path.read_text(encoding="utf-8"))
    bundle = dict(bundle)
    bundle["system"] = str(bundle["system"]) + STRICT_GRIPPER_STATE_INSTRUCTION
    bundle["user"] = (
        str(bundle["user"])
        + "\n\nAdditional constraint: never use state(gripper, open), "
        "state(gripper, closed), or any other state(gripper, value) predicate."
    )
    return path, bundle


def call_openrouter(
    *,
    bundle: dict[str, Any],
    model_id: str,
    max_tokens: int,
    temperature: float,
    timeout: int,
    retries: int,
) -> tuple[dict[str, Any], float, dict[str, int | None], dict[str, Any]]:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set")
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": bundle["system"]},
            {"role": "user", "content": bundle["user"]},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "dag_plan_spec",
                "strict": True,
                "schema": plan_spec_json_schema(),
            },
        },
    }
    body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/",
        "X-Title": "vla-retry-planspec-model-experiment",
    }
    last_error: Exception | None = None
    for attempt in range(retries + 1):
        started = time.time()
        req = urllib.request.Request(OPENROUTER_URL, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw_response = json.loads(response.read().decode("utf-8"))
            latency = time.time() - started
            message = raw_response["choices"][0]["message"]
            content = message.get("content")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict)
                )
            if not content:
                raise RuntimeError(f"empty content from {model_id}")
            plan = json.loads(strip_json_fence(str(content)))
            usage = raw_response.get("usage") or {}
            tokens = {
                "prompt_tokens": usage.get("prompt_tokens"),
                "completion_tokens": usage.get("completion_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
            return plan, latency, tokens, raw_response
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            last_error = RuntimeError(f"OpenRouter HTTP {exc.code}: {detail}")
        except Exception as exc:  # noqa: BLE001 - record model/API failures per task.
            last_error = exc
        if attempt < retries:
            time.sleep(min(2 ** attempt, 8))
    assert last_error is not None
    raise last_error


def validation_errors_for_plan(
    *,
    plan: dict[str, Any],
    bundle: dict[str, Any],
    spec_path: pathlib.Path,
) -> list[str]:
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(dump_json(plan) + "\n", encoding="utf-8")
    errors = validate_plan_spec(plan, bundle.get("metadata", {}))
    try:
        PlanSpecMonitor.from_spec(spec_path)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"[monitor] {type(exc).__name__}: {exc}")
    return errors


def generate_specs(
    *,
    task_ids: list[int],
    models: dict[str, str],
    prompt_dir: pathlib.Path,
    output_dir: pathlib.Path,
    max_tokens: int,
    temperature: float,
    timeout: int,
    retries: int,
    skip_existing: bool,
    regen_invalid_attempts: int,
) -> list[SpecResult]:
    results: list[SpecResult] = []
    for model_key, model_id in models.items():
        tag = model_key or model_tag(model_id)
        for task_id in task_ids:
            prompt_path, bundle = load_prompt_bundle(
                prompt_dir,
                task_id,
            )
            model_dir = output_dir / "specs" / tag
            raw_path = model_dir / f"libero_10_task{task_id}_openrouter_raw_response.json"
            spec_path = model_dir / f"libero_10_task{task_id}_plan_dag.json"
            if skip_existing and spec_path.exists():
                plan = json.loads(spec_path.read_text(encoding="utf-8"))
                errors = validation_errors_for_plan(
                    plan=plan,
                    bundle=bundle,
                    spec_path=spec_path,
                )
                if not errors:
                    results.append(
                        SpecResult(
                            model_key=tag,
                            model_id=model_id,
                            task_id=task_id,
                            prompt_path=str(prompt_path),
                            spec_path=str(spec_path),
                            raw_path=str(raw_path) if raw_path.exists() else None,
                            valid=True,
                            errors=[],
                            latency_sec=None,
                            prompt_tokens=None,
                            completion_tokens=None,
                            total_tokens=None,
                            attempts=0,
                        )
                    )
                    continue
            try:
                current_bundle = bundle
                errors: list[str] = []
                latency_total = 0.0
                prompt_tokens = completion_tokens = total_tokens = None
                valid = False
                attempts_used = 0
                final_raw_path: pathlib.Path | None = None
                for attempt in range(regen_invalid_attempts + 1):
                    attempts_used = attempt + 1
                    if attempt > 0:
                        current_bundle = bundle_with_validation_feedback(bundle, errors)
                    plan, latency, tokens, raw = call_openrouter(
                        bundle=current_bundle,
                        model_id=model_id,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        timeout=timeout,
                        retries=retries,
                    )
                    latency_total += latency
                    prompt_tokens = tokens["prompt_tokens"]
                    completion_tokens = tokens["completion_tokens"]
                    total_tokens = tokens["total_tokens"]
                    model_dir.mkdir(parents=True, exist_ok=True)
                    attempt_raw_path = model_dir / (
                        f"libero_10_task{task_id}_openrouter_attempt{attempt + 1}_raw_response.json"
                    )
                    attempt_spec_path = model_dir / (
                        f"libero_10_task{task_id}_attempt{attempt + 1}_plan_dag.json"
                    )
                    attempt_raw_path.write_text(dump_json(raw) + "\n", encoding="utf-8")
                    errors = validation_errors_for_plan(
                        plan=plan,
                        bundle=bundle,
                        spec_path=attempt_spec_path,
                    )
                    final_raw_path = attempt_raw_path
                    if not errors:
                        raw_path.write_text(dump_json(raw) + "\n", encoding="utf-8")
                        spec_path.write_text(dump_json(plan) + "\n", encoding="utf-8")
                        valid = True
                        break
                results.append(
                    SpecResult(
                        model_key=tag,
                        model_id=model_id,
                        task_id=task_id,
                        prompt_path=str(prompt_path),
                        spec_path=str(spec_path),
                        raw_path=str(final_raw_path or raw_path),
                        valid=valid,
                        errors=errors,
                        latency_sec=latency_total,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        attempts=attempts_used,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    SpecResult(
                        model_key=tag,
                        model_id=model_id,
                        task_id=task_id,
                        prompt_path=str(prompt_path),
                        spec_path=None,
                        raw_path=None,
                        valid=False,
                        errors=[f"{type(exc).__name__}: {exc}"],
                        latency_sec=None,
                        prompt_tokens=None,
                        completion_tokens=None,
                        total_tokens=None,
                        attempts=0,
                    )
                )
    return results


def load_trajectory_sets(row: dict[str, Any]) -> list[tuple[int, set[Any]]]:
    if row.get("predicate_states") is not None:
        return [(int(s["step"]), _predicate_set(s["predicates"])) for s in row["predicate_states"]]
    source = resolve_path(pathlib.Path(row["source_json"]))
    samples = json.loads(source.read_text(encoding="utf-8"))["trajectory"]
    graphs = (sample for sample in samples if "sg" in sample)
    return [(int(s.get("step", i)), _predicate_set(s["sg"])) for i, s in enumerate(graphs)]


def evaluate_model_specs(
    *,
    rows: list[dict[str, Any]],
    spec_results: list[SpecResult],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid_spec_by_model_task: dict[tuple[str, int], pathlib.Path] = {}
    for item in spec_results:
        if item.valid and item.spec_path:
            valid_spec_by_model_task[(item.model_key, item.task_id)] = pathlib.Path(item.spec_path)
    models = sorted({item.model_key for item in spec_results})
    trajectory_cache: dict[str, list[tuple[int, set[Any]]]] = {}
    episode_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for model_key in models:
        predictions: dict[str, bool] = {}
        invalid = 0
        for row in rows:
            episode_id = str(row["episode_id"])
            task_id = int(row["task_id"])
            spec_path = valid_spec_by_model_task.get((model_key, task_id))
            if spec_path is None:
                invalid += 1
                predictions[episode_id] = False
                episode_rows.append(
                    {
                        "model_key": model_key,
                        "episode_id": episode_id,
                        "task_id": task_id,
                        "forced_fault": row.get("forced_fault"),
                        "success": bool(row["success"]),
                        "pred_detected": False,
                        "invalid_reason": "missing_or_invalid_spec",
                    }
                )
                continue
            try:
                if episode_id not in trajectory_cache:
                    trajectory_cache[episode_id] = load_trajectory_sets(row)
                result = run_relverify_on_sets(
                    plan_path=spec_path,
                    trajectory_sets=trajectory_cache[episode_id],
                )
                pred = bool(result["detected"])
                reason = result.get("invalid_reason")
            except Exception as exc:  # noqa: BLE001
                invalid += 1
                pred = False
                reason = f"{type(exc).__name__}: {exc}"
            predictions[episode_id] = pred
            episode_rows.append(
                {
                    "model_key": model_key,
                    "episode_id": episode_id,
                    "task_id": task_id,
                    "forced_fault": row.get("forced_fault"),
                    "success": bool(row["success"]),
                    "pred_detected": pred,
                    "invalid_reason": reason,
                }
            )
        counts = Counts()
        for row in rows:
            counts.add(bool(row["success"]), predictions[str(row["episode_id"])])
        metric = {
            "method": model_key,
            **counts.to_dict(),
            "pred_detected": counts.tp + counts.fp,
            "invalid": invalid,
        }
        metric_rows.append(metric)
    return metric_rows, episode_rows


def run_relverify_on_sets(
    *,
    plan_path: pathlib.Path,
    trajectory_sets: list[tuple[int, set[Any]]],
) -> dict[str, Any]:
    if not trajectory_sets:
        return {"detected": False, "invalid_reason": "empty_trajectory"}
    monitor = RelVerifyMonitor.from_spec(plan_path)
    monitor.initialize(trajectory_sets[0][1])
    previous = trajectory_sets[0][1]
    first_detect_step: int | None = None
    for step_index, current in trajectory_sets[1:]:
        report = monitor.update(step_index, previous, current)
        if report.has_violation:
            first_detect_step = step_index
            break
        previous = current
    terminal = monitor.finalize(trajectory_sets[-1][1])
    return {
        "detected": first_detect_step is not None or not terminal.conformant,
        "online_detected": first_detect_step is not None,
        "terminal_plan_incomplete": not terminal.conformant,
        "first_detect_step": first_detect_step,
        "invalid_reason": None,
    }


def parse_models(value: str) -> dict[str, str]:
    models: dict[str, str] = {}
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" in item:
            key, model_id = item.split("=", 1)
            models[key.strip()] = model_id.strip()
        else:
            models[model_tag(item)] = item
    return models


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def markdown_metrics(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Model | Valid Specs | Recall | FPR | Precision | Accuracy | Invalid Episodes |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row.get('valid_specs', '')} | "
            f"{pct(float(row['failure_recall']))} | "
            f"{pct(float(row['false_positive_rate']))} | "
            f"{pct(float(row['precision']))} | "
            f"{pct(float(row['accuracy']))} | {row['invalid']} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate or replay task specifications on the selected traces."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--prompt-dir", type=pathlib.Path, default=DEFAULT_PROMPT_DIR)
    parser.add_argument("--output-dir", type=pathlib.Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--task-ids", default="0,1,2,3,4,5,6,7,8,9")
    parser.add_argument(
        "--models",
        default=",".join(f"{key}={value}" for key, value in DEFAULT_MODELS.items()),
        help=(
            "Comma-separated OpenRouter models. Use key=model_id to control labels. "
            "Default: gpt41=openai/gpt-4.1, gpt41mini=openai/gpt-4.1-mini, "
            "claude=anthropic/claude-sonnet-4, gemini=google/gemini-2.5-pro."
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument(
        "--regen-invalid-attempts",
        type=int,
        default=2,
        help=(
            "Regenerate a PlanSpec when schema/DAG validation fails. This is "
            "separate from network/API retries."
        ),
    )
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--spec-dir", type=pathlib.Path,
                        help="Read saved specs from this directory in --evaluate-only mode.")
    args = parser.parse_args()

    manifest = resolve_path(args.manifest)
    prompt_dir = resolve_path(args.prompt_dir)
    output_dir = resolve_path(args.output_dir)
    rows = load_jsonl(manifest)
    task_ids = [int(x.strip()) for x in args.task_ids.split(",") if x.strip()]
    models = parse_models(args.models)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.evaluate_only:
        spec_root = resolve_path(args.spec_dir) if args.spec_dir else output_dir / "specs"
        spec_results: list[SpecResult] = []
        for model_key, model_id in models.items():
            for task_id in task_ids:
                spec_path = spec_root / model_key / f"libero_10_task{task_id}_plan_dag.json"
                valid = False
                errors: list[str] = []
                if spec_path.exists():
                    prompt_path, bundle = load_prompt_bundle(
                        prompt_dir,
                        task_id,
                    )
                    plan = json.loads(spec_path.read_text(encoding="utf-8"))
                    errors = validate_plan_spec(plan, bundle.get("metadata", {}))
                    try:
                        RelVerifyMonitor.from_spec(spec_path)
                    except Exception as exc:  # noqa: BLE001
                        errors.append(f"[monitor] {type(exc).__name__}: {exc}")
                    valid = not errors
                spec_results.append(
                    SpecResult(
                        model_key=model_key,
                        model_id=model_id,
                        task_id=task_id,
                        prompt_path=str(prompt_dir / f"task{task_id}" / "dag_gpt55_plan_prompt.json"),
                        spec_path=str(spec_path) if spec_path.exists() else None,
                        raw_path=None,
                        valid=valid,
                        errors=errors if spec_path.exists() else ["missing_spec"],
                        latency_sec=None,
                        prompt_tokens=None,
                        completion_tokens=None,
                        total_tokens=None,
                    )
                )
    else:
        spec_results = generate_specs(
            task_ids=task_ids,
            models=models,
            prompt_dir=prompt_dir,
            output_dir=output_dir,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            timeout=args.timeout,
            retries=args.retries,
            skip_existing=args.skip_existing,
            regen_invalid_attempts=args.regen_invalid_attempts,
        )

    spec_rows = [item.to_dict() for item in spec_results]
    write_csv(output_dir / "planspec_model_generation.csv", spec_rows)
    if args.generate_only:
        metric_rows: list[dict[str, Any]] = []
        episode_rows: list[dict[str, Any]] = []
    else:
        metric_rows, episode_rows = evaluate_model_specs(rows=rows, spec_results=spec_results)
        valid_counts = {
            key: sum(1 for item in spec_results if item.model_key == key and item.valid)
            for key in models
        }
        for row in metric_rows:
            row["valid_specs"] = f"{valid_counts.get(str(row['method']), 0)}/{len(task_ids)}"
        write_csv(output_dir / "planspec_model_eval_metrics.csv", metric_rows)
        write_jsonl(output_dir / "planspec_model_episode_predictions.jsonl", episode_rows)

    summary = {
        "manifest": str(manifest),
        "prompt_dir": str(prompt_dir),
        "output_dir": str(output_dir),
        "task_ids": task_ids,
        "models": models,
        "current_method_prompt_constraints": True,
        "regen_invalid_attempts": args.regen_invalid_attempts,
        "generation": spec_rows,
        "metrics": metric_rows,
    }
    (output_dir / "summary.json").write_text(dump_json(summary) + "\n", encoding="utf-8")
    md = "\n".join(
        [
            "# OpenRouter PlanSpec Model Experiment",
            "",
            f"- Manifest: `{manifest}`",
            f"- Task IDs: {task_ids}",
            f"- Models: {models}",
            "",
            "## Detection Metrics",
            "",
            markdown_metrics(metric_rows) if metric_rows else "_Generation only._",
            "",
            "## Generated Files",
            "",
            f"- Generation CSV: `{output_dir / 'planspec_model_generation.csv'}`",
            f"- Metrics CSV: `{output_dir / 'planspec_model_eval_metrics.csv'}`",
            f"- Episode predictions: `{output_dir / 'planspec_model_episode_predictions.jsonl'}`",
            "",
        ]
    )
    (output_dir / "summary.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
