from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import socket
import sys
import time
import urllib.error
import urllib.request
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semantic_eval_client.bootstrap import configure_imports

configure_imports()

from vla_runtime.task_monitor import relation_to_predicate


DEFAULT_MANIFEST = PACKAGE_ROOT / "metadata" / "manifest.jsonl"
DEFAULT_OUTPUT = PACKAGE_ROOT / "metadata" / "llm_planspec_event_stream_results.jsonl"
DEFAULT_PLAN_SPEC_DIR = PACKAGE_ROOT / "plan_specs"
DEFAULT_API_BASE = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODEL = "openai/gpt-4o-mini"
SCENE_GRAPH_NOTATION = """Predicate notation:
- state(entity, open): an articulated entity is open or on.
- state(entity, closed): an articulated entity is closed or off.
- on(object, support): object is on a support surface or object.
- inside(object, container): object is inside a container.
- grasped(gripper, object): the gripper is holding an object.
- contact(entity1, entity2): two entities are in contact.
- A signed event +p means predicate p is added; -p means predicate p is removed."""


def _resolve_path(
    path: str | pathlib.Path | None,
    base: pathlib.Path = PACKAGE_ROOT,
) -> pathlib.Path | None:
    if path is None:
        return None
    raw = pathlib.Path(path)
    if raw.is_absolute():
        return raw
    cwd_candidate = pathlib.Path.cwd() / raw
    repo_candidate = REPO_ROOT / raw
    base_candidate = base / raw
    if raw.parts and raw.parts[0] == PACKAGE_ROOT.name:
        return repo_candidate
    for candidate in (cwd_candidate, base_candidate, repo_candidate):
        if candidate.exists():
            return candidate
    return base_candidate


def _read_json(path: pathlib.Path) -> Any:
    return json.loads(path.read_text())


def _append_jsonl_row(path: pathlib.Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def _load_manifest(path: pathlib.Path) -> list[dict[str, Any]]:
    records = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))
    return records


def _relation_to_text(relation: dict[str, Any]) -> str | None:
    predicate = relation_to_predicate(relation)
    return None if predicate is None else str(predicate)


def _scene_graph_text(sg: list[dict[str, Any]] | None, max_items: int = 120) -> str:
    items = sorted(
        text
        for relation in (sg or [])
        if (text := _relation_to_text(relation)) is not None
    )
    if len(items) > max_items:
        items = items[:max_items] + [f"... ({len(items) - max_items} more predicates omitted)"]
    return "\n".join(f"- {item}" for item in items) if items else "- empty scene graph"


def _initial_scene_graph(episode: dict[str, Any]) -> list[dict[str, Any]]:
    for item in episode.get("trajectory") or []:
        sg = item.get("sg")
        if sg is not None:
            return list(sg)
    return []


def _format_signed_event_stream(
    episode: dict[str, Any],
    *,
    max_event_lines: int,
) -> tuple[str, int, bool]:
    lines: list[str] = []
    total_event_lines = 0
    for item in episode.get("trajectory") or []:
        diff = item.get("sg_diff") or {}
        events: list[str] = []
        for relation in diff.get("added") or []:
            text = _relation_to_text(relation)
            if text is not None:
                events.append(f"+{text}")
        for relation in diff.get("removed") or []:
            text = _relation_to_text(relation)
            if text is not None:
                events.append(f"-{text}")
        if not events:
            continue
        total_event_lines += 1
        if max_event_lines > 0 and len(lines) >= max_event_lines:
            continue
        step = item.get("step", "?")
        lines.append(f"step {step}: " + "; ".join(events))

    truncated = max_event_lines > 0 and total_event_lines > max_event_lines
    if truncated:
        lines.append(f"... truncated {total_event_lines - max_event_lines} additional event lines")
    if not lines:
        return "No signed predicate events were observed.", 0, False
    return "\n".join(lines), total_event_lines, truncated


def _format_plan_spec_for_prompt(spec: dict[str, Any]) -> str:
    compact = {
        "task": spec.get("task"),
        "language": spec.get("language"),
        "allowed_predicates": spec.get("allowed_predicates", []),
        "steps": [
            {
                "id": step.get("id"),
                "name": step.get("name"),
                "description": step.get("description"),
                "precondition": step.get("precondition", []),
                "effect": step.get("effect", []),
                "postcondition": step.get("postcondition", []),
            }
            for step in spec.get("steps", [])
        ],
        "dependencies": spec.get("dependencies", []),
    }
    return json.dumps(compact, ensure_ascii=False, indent=2)


def _load_plan_spec_for_record(record: dict[str, Any], plan_spec_dir: pathlib.Path) -> tuple[pathlib.Path, str]:
    task_id = int(record.get("task_id", -1))
    candidates: list[pathlib.Path | None] = []
    if record.get("plan_spec_path"):
        candidates.append(_resolve_path(record.get("plan_spec_path")))
    if task_id >= 0:
        candidates.append(plan_spec_dir / f"libero_10_task{task_id}_plan_dag_gpt55.json")
        candidates.append(plan_spec_dir / f"libero_10_task{task_id}_plan_dag.json")
    for candidate in candidates:
        if candidate is not None and candidate.exists():
            return candidate, _format_plan_spec_for_prompt(_read_json(candidate))
    searched = ", ".join(str(path) for path in candidates if path is not None)
    raise FileNotFoundError(f"PlanSpec not found for task_id={task_id}; searched: {searched}")


def _json_from_text(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", stripped, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise


def _call_chat_completion(
    *,
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    request = urllib.request.Request(
        api_base,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://semantic-eval.local",
            "X-Title": "semantic-eval-planspec-event-stream-baseline",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM request failed: HTTP {exc.code}: {body}") from exc


def _call_chat_completion_with_retries(
    *,
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int,
    max_retries: int,
    retry_sleep: float,
    retry_backoff: float,
) -> dict[str, Any]:
    attempt = 0
    delay = retry_sleep
    while True:
        try:
            return _call_chat_completion(
                api_base=api_base,
                api_key=api_key,
                model=model,
                messages=messages,
                timeout=timeout,
            )
        except (
            RuntimeError,
            TimeoutError,
            socket.timeout,
            urllib.error.URLError,
            json.JSONDecodeError,
        ) as exc:
            attempt += 1
            if attempt > max_retries:
                raise RuntimeError(
                    f"LLM request failed after {max_retries + 1} attempts: {exc}"
                ) from exc
            print(
                f"[retry] LLM request failed ({type(exc).__name__}: {exc}); "
                f"attempt {attempt}/{max_retries}, sleep={delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            delay *= retry_backoff


def _llm_json_with_retries(
    *,
    api_base: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    timeout: int,
    max_retries: int,
    retry_sleep: float,
    retry_backoff: float,
) -> tuple[dict[str, Any], str]:
    attempt = 0
    delay = retry_sleep
    while True:
        response = _call_chat_completion_with_retries(
            api_base=api_base,
            api_key=api_key,
            model=model,
            messages=messages,
            timeout=timeout,
            max_retries=max_retries,
            retry_sleep=retry_sleep,
            retry_backoff=retry_backoff,
        )
        try:
            content = response["choices"][0]["message"]["content"]
            return _json_from_text(content), content
        except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
            attempt += 1
            if attempt > max_retries:
                raise RuntimeError(
                    f"invalid LLM response after {max_retries + 1} attempts: {response}"
                ) from exc
            print(
                f"[retry] invalid LLM JSON ({type(exc).__name__}: {exc}); "
                f"attempt {attempt}/{max_retries}, sleep={delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            delay *= retry_backoff


def _normalize_verdict(value: Any) -> str:
    text = str(value or "").strip().lower().replace("_", "-")
    if text in {"conformant", "ok", "success", "valid", "compliant"}:
        return "conformant"
    if text in {
        "non-conformant",
        "nonconformant",
        "non conformant",
        "error",
        "failure",
        "failed",
        "invalid",
        "violation",
        "violated",
    }:
        return "non-conformant"
    return "non-conformant" if "non" in text or "error" in text or "fail" in text else "conformant"


def _build_prompt(
    *,
    task_description: str,
    initial_scene_graph_text: str,
    plan_spec_text: str,
    event_stream_text: str,
    event_line_count: int,
    event_stream_truncated: bool,
) -> list[dict[str, str]]:
    truncation_note = (
        "\nThe event stream was truncated because it was too long; judge only from the provided prefix."
        if event_stream_truncated
        else ""
    )
    user = f"""Task instruction:
{task_description}

{SCENE_GRAPH_NOTATION}

Initial scene graph:
```text
{initial_scene_graph_text}
```

Generated PlanSpec:
```json
{plan_spec_text}
```

Signed predicate event stream ({event_line_count} event lines):
```text
{event_stream_text}
```
{truncation_note}

Decide whether the full predicate event stream is conformant with the generated PlanSpec.
Use the initial scene graph as the starting state and interpret signed events as predicate additions/removals.
Judge non-conformant only when the event stream provides evidence of a PlanSpec violation or the final inferred state fails the task specification.

Return JSON only:
{{
  "verdict": "conformant | non-conformant",
  "failure_type": "None | precondition_violation | ordering_error | incomplete_milestone | unsatisfied_terminal_goal | wrong_object_or_target | other",
  "failure_evidence": "concise evidence; use None if conformant",
  "trigger_step": integer or null,
  "planspec_step_id": integer or null,
  "missing_predicates": [],
  "confidence": number between 0 and 1
}}
"""
    return [
        {
            "role": "system",
            "content": (
                "You are a strict but conservative task-plan conformance checker. "
                "You receive a task instruction, an initial scene graph, a generated "
                "PlanSpec, and a signed predicate event stream. Return JSON only."
            ),
        },
        {"role": "user", "content": user},
    ]


def _planspec_event_check(
    *,
    task_description: str,
    initial_scene_graph_text: str,
    plan_spec_text: str,
    event_stream_text: str,
    event_line_count: int,
    event_stream_truncated: bool,
    api_base: str,
    api_key: str,
    model: str,
    timeout: int,
    max_retries: int,
    retry_sleep: float,
    retry_backoff: float,
    include_prompts: bool,
) -> dict[str, Any]:
    messages = _build_prompt(
        task_description=task_description,
        initial_scene_graph_text=initial_scene_graph_text,
        plan_spec_text=plan_spec_text,
        event_stream_text=event_stream_text,
        event_line_count=event_line_count,
        event_stream_truncated=event_stream_truncated,
    )
    parsed, content = _llm_json_with_retries(
        api_base=api_base,
        api_key=api_key,
        model=model,
        messages=messages,
        timeout=timeout,
        max_retries=max_retries,
        retry_sleep=retry_sleep,
        retry_backoff=retry_backoff,
    )
    verdict = _normalize_verdict(parsed.get("verdict", parsed.get("conformance")))
    result = {
        "verdict": verdict,
        "failure_type": str(parsed.get("failure_type", "None")),
        "failure_evidence": parsed.get("failure_evidence", parsed.get("evidence", "")),
        "trigger_step": parsed.get("trigger_step"),
        "planspec_step_id": parsed.get("planspec_step_id"),
        "missing_predicates": parsed.get("missing_predicates", []),
        "confidence": parsed.get("confidence"),
        "raw_response": content,
    }
    if include_prompts:
        result["prompt"] = messages
    return result


def _planspec_event_detection(
    *,
    episode: dict[str, Any],
    plan_spec_text: str,
    api_base: str,
    api_key: str,
    model: str,
    timeout: int,
    max_retries: int,
    retry_sleep: float,
    retry_backoff: float,
    include_prompts: bool,
    max_event_lines: int,
) -> dict[str, Any]:
    task_description = str(episode.get("task_description", ""))
    initial_scene_graph_text = _scene_graph_text(_initial_scene_graph(episode))
    event_stream_text, event_line_count, event_stream_truncated = _format_signed_event_stream(
        episode,
        max_event_lines=max_event_lines,
    )
    check = _planspec_event_check(
        task_description=task_description,
        initial_scene_graph_text=initial_scene_graph_text,
        plan_spec_text=plan_spec_text,
        event_stream_text=event_stream_text,
        event_line_count=event_line_count,
        event_stream_truncated=event_stream_truncated,
        api_base=api_base,
        api_key=api_key,
        model=model,
        timeout=timeout,
        max_retries=max_retries,
        retry_sleep=retry_sleep,
        retry_backoff=retry_backoff,
        include_prompts=include_prompts,
    )
    pred_detected = check["verdict"] == "non-conformant"
    return {
        "pred_detected": pred_detected,
        "pred_label": "error" if pred_detected else "ok",
        "pred_error_type": (
            f"llm_planspec_event_{check.get('failure_type') or 'non_conformant'}"
            if pred_detected
            else None
        ),
        "pred_detect_step": check.get("trigger_step"),
        "failed_step_id": check.get("planspec_step_id"),
        "failed_step_name": None,
        "failed_subgoal": [],
        "failed_goal": task_description if pred_detected else None,
        "missing_postconditions": check.get("missing_predicates") or [],
        "achieved_subgoals": [],
        "llm_checks": [
            {
                "stage": "full_event_stream",
                "verdict": check["verdict"],
                "failure_type": check.get("failure_type"),
                "failure_evidence": check.get("failure_evidence"),
                "trigger_step": check.get("trigger_step"),
                "planspec_step_id": check.get("planspec_step_id"),
                "missing_predicates": check.get("missing_predicates"),
                "confidence": check.get("confidence"),
                "event_line_count": event_line_count,
                "event_stream_truncated": event_stream_truncated,
                "signed_event_stream": event_stream_text,
                "raw_response": check.get("raw_response"),
                **({"prompt": check["prompt"]} if "prompt" in check else {}),
            }
        ],
        "notes": (
            "LLM judged the signed predicate event stream non-conformant with PlanSpec."
            if pred_detected
            else "LLM judged the signed predicate event stream conformant with PlanSpec."
        ),
    }


def _result_row(
    *,
    record: dict[str, Any],
    episode: dict[str, Any],
    source_json: pathlib.Path,
    plan_spec_path: pathlib.Path,
    method: str,
    detection: dict[str, Any],
) -> dict[str, Any]:
    success = bool(record.get("success", episode.get("success", False)))
    pred_detected = bool(detection["pred_detected"])
    return {
        "episode_id": record.get("episode_id"),
        "method": method,
        "task_id": int(record.get("task_id", episode.get("task_id", -1))),
        "source_json": str(source_json),
        "video_path": record.get("video_path"),
        "plan_spec_path": str(plan_spec_path),
        "reference_success": success,
        "reference_detected": record.get("detected"),
        "reference_online_detected": record.get("online_detected"),
        "reference_terminal_plan_incomplete": record.get("terminal_plan_incomplete"),
        "valid_prediction": True,
        "pred_label": detection["pred_label"],
        "pred_detected": pred_detected,
        "pred_error_type": detection["pred_error_type"],
        "pred_detect_step": detection["pred_detect_step"],
        "score": 1.0 if pred_detected else 0.0,
        "failed_step_id": detection["failed_step_id"],
        "failed_step_name": detection["failed_step_name"],
        "failed_subgoal": detection["failed_subgoal"],
        "failed_goal": detection["failed_goal"],
        "missing_postconditions": detection["missing_postconditions"],
        "achieved_subgoals": detection["achieved_subgoals"],
        "notes": detection["notes"],
        "confusion_cell": (
            "err->err" if (not success and pred_detected)
            else "err->ok" if (not success and not pred_detected)
            else "ok->err" if (success and pred_detected)
            else "ok->ok"
        ),
        "llm_checks": detection["llm_checks"],
    }


def _runtime_error_row(
    *,
    record: dict[str, Any],
    source_json: pathlib.Path | None,
    plan_spec_path: pathlib.Path | None,
    method: str,
    error: BaseException,
) -> dict[str, Any]:
    return {
        "episode_id": record.get("episode_id"),
        "method": method,
        "task_id": int(record.get("task_id", -1)),
        "source_json": str(source_json) if source_json is not None else record.get("source_json"),
        "video_path": record.get("video_path"),
        "plan_spec_path": str(plan_spec_path) if plan_spec_path is not None else None,
        "reference_success": bool(record.get("success", False)),
        "reference_detected": record.get("detected"),
        "reference_online_detected": record.get("online_detected"),
        "reference_terminal_plan_incomplete": record.get("terminal_plan_incomplete"),
        "valid_prediction": False,
        "pred_label": "runtime_error",
        "pred_detected": None,
        "pred_error_type": "detector_runtime_error",
        "pred_detect_step": None,
        "score": None,
        "failed_step_id": None,
        "failed_step_name": None,
        "failed_subgoal": [],
        "failed_goal": record.get("task_description"),
        "missing_postconditions": [],
        "achieved_subgoals": [],
        "notes": f"{type(error).__name__}: {error}",
        "confusion_cell": "runtime_error",
        "llm_checks": [],
    }


def _method_name(model: str, tag: str) -> str:
    return tag or f"llm_planspec_event_stream/{model}"


def _row_key(row: dict[str, Any]) -> str:
    return f"{row.get('method')}::{row.get('episode_id')}"


def _record_key(args: argparse.Namespace, record: dict[str, Any]) -> str:
    return f"{_method_name(args.model, args.method_tag)}::{record.get('episode_id')}"


def _load_existing_result_keys(path: pathlib.Path) -> set[str]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("valid_prediction") is False:
            continue
        keys.add(_row_key(row))
    return keys


def _load_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    manifest_path = _resolve_path(args.manifest)
    assert manifest_path is not None
    records = _load_manifest(manifest_path)
    if args.limit is not None:
        records = records[: args.limit]
    return records


def _api_key_for_args(args: argparse.Namespace) -> str:
    api_key = args.api_key or os.environ.get(args.api_key_env, "")
    if not api_key:
        raise SystemExit(f"this script requires --api-key or ${args.api_key_env}")
    return api_key


def _detect_record(
    args: argparse.Namespace,
    record: dict[str, Any],
    api_key: str,
    method: str,
) -> dict[str, Any]:
    source_json = _resolve_path(record["source_json"])
    plan_spec_dir = _resolve_path(args.plan_spec_dir)
    assert source_json is not None
    assert plan_spec_dir is not None
    episode = _read_json(source_json)
    plan_spec_path, plan_spec_text = _load_plan_spec_for_record(record, plan_spec_dir)
    detection = _planspec_event_detection(
        episode=episode,
        plan_spec_text=plan_spec_text,
        api_base=args.api_base,
        api_key=api_key,
        model=args.model,
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_sleep=args.retry_sleep,
        retry_backoff=args.retry_backoff,
        include_prompts=args.include_prompts,
        max_event_lines=args.max_event_lines,
    )
    return _result_row(
        record=record,
        episode=episode,
        source_json=source_json,
        plan_spec_path=plan_spec_path,
        method=method,
        detection=detection,
    )


def run_baseline_incremental(args: argparse.Namespace, output: pathlib.Path) -> tuple[int, int]:
    records = _load_records(args)
    api_key = _api_key_for_args(args)
    method = _method_name(args.model, args.method_tag)
    existing_keys = _load_existing_result_keys(output) if args.resume else set()
    if not args.resume:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("")

    pending: list[tuple[int, dict[str, Any]]] = []
    skipped = 0
    for idx, record in enumerate(records, start=1):
        if _record_key(args, record) in existing_keys:
            skipped += 1
            if args.print_examples:
                print(f"[{idx}/{len(records)}] {record.get('episode_id')} skipped existing result")
            continue
        pending.append((idx, record))

    def run_one(item: tuple[int, dict[str, Any]]) -> tuple[int, dict[str, Any]]:
        idx, record = item
        source_json = _resolve_path(record.get("source_json"))
        plan_spec_path = None
        plan_spec_dir = _resolve_path(args.plan_spec_dir)
        if plan_spec_dir is not None:
            try:
                plan_spec_path, _ = _load_plan_spec_for_record(record, plan_spec_dir)
            except Exception:
                plan_spec_path = None
        try:
            row = _detect_record(args, record, api_key, method)
        except Exception as exc:
            row = _runtime_error_row(
                record=record,
                source_json=source_json,
                plan_spec_path=plan_spec_path,
                method=method,
                error=exc,
            )
            print(
                f"[error] {record.get('episode_id')} failed after retries: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        return idx, row

    written = 0

    def save_completed(idx: int, row: dict[str, Any]) -> None:
        nonlocal written
        _append_jsonl_row(output, row)
        existing_keys.add(_row_key(row))
        written += 1
        if args.print_examples:
            print(
                f"[{idx}/{len(records)}] {row['episode_id']} "
                f"task={row['task_id']} ref_success={row['reference_success']} "
                f"pred={row['pred_label']} cell={row['confusion_cell']} "
                f"error_type={row['pred_error_type']} saved={output}"
            )

    workers = max(1, int(args.workers))
    if workers <= 1:
        for item in pending:
            save_completed(*run_one(item))
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(run_one, item) for item in pending]
            for future in concurrent.futures.as_completed(futures):
                save_completed(*future.result())
    return written, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run an LLM PlanSpec event-stream conformance baseline on frozen rollouts."
        )
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--plan-spec-dir", type=pathlib.Path, default=DEFAULT_PLAN_SPEC_DIR)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--method-tag", default="")
    parser.add_argument("--timeout", type=int, default=120)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--retry-backoff", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--max-event-lines",
        type=int,
        default=0,
        help="Maximum signed event lines included in each prompt; <=0 keeps all events.",
    )
    parser.add_argument("--include-prompts", action="store_true")
    parser.add_argument("--print-examples", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output file and skip episode/model pairs already saved.",
    )
    args = parser.parse_args()

    output = _resolve_path(args.output)
    assert output is not None
    written, skipped = run_baseline_incremental(args, output)
    print(
        f"wrote {written} LLM PlanSpec event-stream baseline rows -> {output}"
        + (f" (skipped {skipped} existing rows)" if skipped else "")
    )


if __name__ == "__main__":
    main()
