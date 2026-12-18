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

from vla_runtime.task_monitor import Predicate, relation_to_predicate


DEFAULT_MANIFEST = PACKAGE_ROOT / "metadata" / "manifest.jsonl"
DEFAULT_OUTPUT = PACKAGE_ROOT / "metadata" / "reflect_goal_llm_results.jsonl"
DEFAULT_API_BASE = "https://openrouter.ai/api/v1/chat/completions"
SCENE_GRAPH_NOTATION = """Scene graph notation:
- state(entity, open): a door, drawer, stove, or other articulated entity is open/on.
- state(entity, closed): a door, drawer, stove, or other articulated entity is closed/off.
- white_cabinet_1 means the bottom drawer of the cabinet.
- desk_caddy_1 means the the back compartment of the caddy"""


def _resolve_path(path: str | pathlib.Path, base: pathlib.Path = PACKAGE_ROOT) -> pathlib.Path:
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


def _relation_to_text(rel: dict[str, Any]) -> str | None:
    pred = relation_to_predicate(rel)
    return None if pred is None else str(pred)


def _scene_graph_predicates(sg: list[dict[str, Any]]) -> set[Predicate]:
    preds: set[Predicate] = set()
    for rel in sg:
        pred = relation_to_predicate(rel)
        if pred is not None:
            preds.add(pred)
    return preds


def _scene_graph_text(sg: list[dict[str, Any]], max_items: int = 80) -> str:
    items = sorted(text for rel in sg if (text := _relation_to_text(rel)) is not None)
    if len(items) > max_items:
        items = items[:max_items] + [f"... ({len(items) - max_items} more predicates omitted)"]
    return "\n".join(f"- {item}" for item in items) if items else "- empty scene graph"


def _trajectory_sg_frames(episode: dict[str, Any]) -> list[tuple[int, list[dict[str, Any]], set[Predicate]]]:
    frames = []
    for item in episode.get("trajectory") or []:
        sg = item.get("sg")
        if sg is None:
            continue
        step = int(item.get("step", len(frames)))
        sg_list = list(sg)
        frames.append((step, sg_list, _scene_graph_predicates(sg_list)))
    return frames


def _scene_graph_event_frames(
    episode: dict[str, Any],
) -> list[tuple[int, list[dict[str, Any]], set[Predicate]]]:
    frames = _trajectory_sg_frames(episode)
    events = []
    previous: set[Predicate] | None = None
    for step, sg, preds in frames:
        if previous is None or preds != previous:
            events.append((step, sg, preds))
            previous = preds
    return events


def _last_frame(episode: dict[str, Any]) -> tuple[int | None, list[dict[str, Any]], set[Predicate]]:
    frames = _trajectory_sg_frames(episode)
    if not frames:
        return None, [], set()
    return frames[-1]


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
            "X-Title": "semantic-eval-reflect-goal-baseline",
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


def _normalize_goal_status(parsed: dict[str, Any]) -> str:
    raw = parsed.get("goal_status", parsed.get("overall_status", parsed.get("task_status")))
    if raw is None and "task_satisfied" in parsed:
        raw = "success" if parsed.get("task_satisfied") else "on progress"
    status = str(raw or "on progress").strip().lower()
    aliases = {
        "ok": "success",
        "complete": "success",
        "completed": "success",
        "satisfied": "success",
        "task_success": "success",
        "task success": "success",
        "in_progress": "on progress",
        "on_progress": "on progress",
        "progress": "on progress",
        "pending": "on progress",
        "not yet": "on progress",
        "not_yet": "on progress",
        "failure": "error",
        "failed": "error",
        "violated": "error",
        "violation": "error",
    }
    status = aliases.get(status, status)
    return status if status in {"success", "on progress", "error"} else "on progress"


def _reflect_goal_prompt(
    *,
    task_description: str,
    scene_step: int | None,
    scene_graph: list[dict[str, Any]],
    final_check: bool,
) -> list[dict[str, str]]:
    scope = (
        "final scene graph"
        if final_check
        else f"scene graph at step {scene_step}" if scene_step is not None
        else "current scene graph"
    )
    final_note = (
        "\nThis is the final scene graph. If the task goal is not satisfied in this "
        "final scene graph, return \"error\".\n"
        if final_check
        else (
            "\nThis is an intermediate scene graph. Be conservative: return "
            "\"on progress\" unless the state contains explicit evidence that "
            "the execution has already made a semantically wrong task-relevant "
            "change. Missing final goal relations, temporary contacts, releases, "
            "or re-grasps are not errors by themselves.\n"
        )
    )
    user = f"""Task goal:
{task_description}

{SCENE_GRAPH_NOTATION}

Current {scope}:
{_scene_graph_text(scene_graph)}

Refer to the scene graph notation, decide the relation between the scene graph and the task goal:
- success: the scene graph satisfies the task goal.
- on progress: the scene graph does not satisfy the task goal yet, but it is still compatible with reasonable progress.
- error: use this only when the scene graph gives explicit task-relevant evidence of a wrong object, wrong target, wrong final relation, or an unrecoverable contradiction; for the final scene graph, also use error when the task goal is not satisfied.
{final_note}

Return JSON only:
{{
  "goal_status": "success | on progress | error",
  "reason": "one short sentence",
  "confidence": number between 0 and 1
}}
"""
    return [
        {
            "role": "system",
            "content": (
                "You are a robot execution verifier. Decide whether "
                "a textual scene graph satisfies, is still compatible with, or "
                "contradicts the task goal. Return JSON only."
            ),
        },
        {"role": "user", "content": user},
    ]


def _reflect_goal_check(
    *,
    task_description: str,
    scene_step: int | None,
    scene_graph: list[dict[str, Any]],
    final_check: bool,
    api_base: str,
    api_key: str,
    model: str,
    timeout: int,
    max_retries: int,
    retry_sleep: float,
    retry_backoff: float,
    include_prompts: bool,
) -> dict[str, Any]:
    messages = _reflect_goal_prompt(
        task_description=task_description,
        scene_step=scene_step,
        scene_graph=scene_graph,
        final_check=final_check,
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
    result = {
        "goal_status": _normalize_goal_status(parsed),
        "reason": str(parsed.get("reason", "")),
        "confidence": parsed.get("confidence"),
        "raw_response": content,
    }
    if include_prompts:
        result["prompt"] = messages
    return result


def _reflect_goal_detection(
    *,
    episode: dict[str, Any],
    api_base: str,
    api_key: str,
    model: str,
    timeout: int,
    max_retries: int,
    retry_sleep: float,
    retry_backoff: float,
    include_prompts: bool,
    sleep_seconds: float,
) -> dict[str, Any]:
    frames = _scene_graph_event_frames(episode)
    final_step, final_sg, _final_preds = _last_frame(episode)
    task_description = str(episode.get("task_description", ""))
    llm_checks: list[dict[str, Any]] = []

    for scene_step, scene_graph, _preds in frames:
        check = _reflect_goal_check(
            task_description=task_description,
            scene_step=scene_step,
            scene_graph=scene_graph,
            final_check=False,
            api_base=api_base,
            api_key=api_key,
            model=model,
            timeout=timeout,
            max_retries=max_retries,
            retry_sleep=retry_sleep,
            retry_backoff=retry_backoff,
            include_prompts=include_prompts,
        )
        llm_checks.append({"stage": "event", "scene_step": scene_step, **check})
        if sleep_seconds:
            time.sleep(sleep_seconds)
        if check["goal_status"] == "error":
            return {
                "pred_detected": True,
                "pred_label": "error",
                "pred_error_type": "llm_goal_error",
                "pred_detect_step": scene_step,
                "failed_step_id": None,
                "failed_step_name": None,
                "failed_subgoal": [],
                "failed_goal": task_description,
                "missing_postconditions": [],
                "achieved_subgoals": [],
                "llm_checks": llm_checks,
                "notes": "REFLECT-style goal verifier detected a semantic error.",
            }

    final_check = _reflect_goal_check(
        task_description=task_description,
        scene_step=final_step,
        scene_graph=final_sg,
        final_check=True,
        api_base=api_base,
        api_key=api_key,
        model=model,
        timeout=timeout,
        max_retries=max_retries,
        retry_sleep=retry_sleep,
        retry_backoff=retry_backoff,
        include_prompts=include_prompts,
    )
    llm_checks.append({"stage": "final", "scene_step": final_step, **final_check})
    if final_check["goal_status"] != "success":
        return {
            "pred_detected": True,
            "pred_label": "error",
            "pred_error_type": (
                "llm_goal_final_error"
                if final_check["goal_status"] == "error"
                else "terminal_goal_incomplete"
            ),
            "pred_detect_step": final_step,
            "failed_step_id": None,
            "failed_step_name": None,
            "failed_subgoal": [],
            "failed_goal": task_description,
            "missing_postconditions": [],
            "achieved_subgoals": [],
            "llm_checks": llm_checks,
            "notes": "Final scene graph was not judged as task-goal success.",
        }
    return {
        "pred_detected": False,
        "pred_label": "ok",
        "pred_error_type": None,
        "pred_detect_step": None,
        "failed_step_id": None,
        "failed_step_name": None,
        "failed_subgoal": [],
        "failed_goal": None,
        "missing_postconditions": [],
        "achieved_subgoals": [],
        "llm_checks": llm_checks,
        "notes": "REFLECT-style goal verifier judged the final scene graph as task-goal success.",
    }


def _result_row(
    *,
    record: dict[str, Any],
    episode: dict[str, Any],
    source_json: pathlib.Path,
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
        "plan_spec_path": None,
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
    method: str,
    error: BaseException,
) -> dict[str, Any]:
    return {
        "episode_id": record.get("episode_id"),
        "method": method,
        "task_id": int(record.get("task_id", -1)),
        "source_json": str(source_json) if source_json is not None else record.get("source_json"),
        "video_path": record.get("video_path"),
        "plan_spec_path": None,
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


def _method_name(model: str) -> str:
    return f"reflect_goal_llm/{model}"


def _row_key(row: dict[str, Any]) -> str:
    return f"{row.get('method')}::{row.get('episode_id')}"


def _record_key(args: argparse.Namespace, record: dict[str, Any]) -> str:
    return f"{_method_name(args.model)}::{record.get('episode_id')}"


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
) -> dict[str, Any]:
    source_json = _resolve_path(record["source_json"])
    episode = _read_json(source_json)
    detection = _reflect_goal_detection(
        episode=episode,
        api_base=args.api_base,
        api_key=api_key,
        model=args.model,
        timeout=args.timeout,
        max_retries=args.max_retries,
        retry_sleep=args.retry_sleep,
        retry_backoff=args.retry_backoff,
        include_prompts=args.include_prompts,
        sleep_seconds=args.sleep,
    )
    return _result_row(
        record=record,
        episode=episode,
        source_json=source_json,
        method=_method_name(args.model),
        detection=detection,
    )


def run_reflect_baseline_incremental(args: argparse.Namespace, output: pathlib.Path) -> tuple[int, int]:
    records = _load_records(args)
    api_key = _api_key_for_args(args)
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
        source_json = None
        try:
            source_json = _resolve_path(record["source_json"])
            row = _detect_record(args, record, api_key)
        except Exception as exc:
            row = _runtime_error_row(
                record=record,
                source_json=source_json,
                method=_method_name(args.model),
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
        description="Run a REFLECT-style goal-state LLM baseline on frozen rollouts."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--api-base", default=DEFAULT_API_BASE)
    parser.add_argument("--api-key", default="")
    parser.add_argument("--api-key-env", default="OPENROUTER_API_KEY")
    parser.add_argument("--model", default="openai/gpt-4o-mini")
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--retry-backoff", type=float, default=1.5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--include-prompts", action="store_true")
    parser.add_argument("--print-examples", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output file and skip episode/model pairs already saved.",
    )
    args = parser.parse_args()

    output = _resolve_path(args.output)
    written, skipped = run_reflect_baseline_incremental(args, output)
    print(
        f"wrote {written} REFLECT-style goal baseline rows -> {output}"
        + (f" (skipped {skipped} existing rows)" if skipped else "")
    )


if __name__ == "__main__":
    main()
