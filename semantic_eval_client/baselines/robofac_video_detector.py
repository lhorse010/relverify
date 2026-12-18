from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import pathlib
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = PACKAGE_ROOT.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semantic_eval_client.bootstrap import configure_imports

configure_imports()


DEFAULT_MANIFEST = PACKAGE_ROOT / "metadata" / "manifest.jsonl"
DEFAULT_OUTPUT = PACKAGE_ROOT / "metadata" / "robofac_full_video_vqa_results.jsonl"
DEFAULT_MODEL_NAME = "RoboFAC-7B"
DEFAULT_MODEL_URL = "http://127.0.0.1:8000/v1"
DEFAULT_MAX_TOKENS = 96
DEFAULT_VIDEO_SOURCE = "data_url"


def _resolve_path(path: str | pathlib.Path | None, base: pathlib.Path = PACKAGE_ROOT) -> pathlib.Path | None:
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


def _append_jsonl_row(path: pathlib.Path, row: dict[str, Any], lock: threading.Lock | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if lock is None:
        with path.open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
        return
    with lock:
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


def _safe_parse(text: str, key: str, default: str = "") -> str:
    keys = ["Completed", "Success", "Answer", "Evidence", "Reason", "Error"]
    other_keys = "|".join(re.escape(k) for k in keys if k != key)
    pattern = rf"{re.escape(key)}\s*[:：]\s*(.*?)(?=\n\s*(?:{other_keys})\s*[:：]|\Z)"
    match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip().strip("*# \n-")
    return default


def _normalize_completion_bool(value: str) -> bool | None:
    text = str(value or "").lower().strip()
    text = re.sub(r"^[^a-z0-9]+", "", text)

    if text in {"yes", "y", "true", "complete", "completed", "success", "successful", "succeeded"}:
        return True
    if text.startswith("yes"):
        return True

    if text in {"no", "n", "false", "incomplete", "not complete", "not completed", "failed", "failure", "unsuccessful"}:
        return False
    if text.startswith("no"):
        return False

    negative_patterns = (
        "did not complete",
        "does not complete",
        "not complete",
        "not completed",
        "not successfully completed",
        "incomplete",
        "failed to complete",
        "fails to complete",
        "unsuccessful",
        "not accomplished",
        "not satisfy",
        "does not satisfy",
    )
    if any(pattern in text for pattern in negative_patterns):
        return False

    positive_patterns = (
        "successfully completed",
        "task completed",
        "completed the task",
        "satisfies the instruction",
        "accomplished",
        "succeeded",
        "successful",
    )
    if any(pattern in text for pattern in positive_patterns):
        return True

    return None


def _parse_vqa_completion_response(text: str) -> dict[str, Any]:
    try:
        parsed = _json_from_text(text)
        completion_raw = parsed.get(
            "completed",
            parsed.get(
                "Completed",
                parsed.get(
                    "task_completed",
                    parsed.get("Task Completed", parsed.get("success", parsed.get("Success", ""))),
                ),
            ),
        )
        evidence = str(
            parsed.get("evidence", parsed.get("Evidence", parsed.get("reason", parsed.get("Reason", ""))))
        ).strip()
    except json.JSONDecodeError:
        completion_raw = (
            _safe_parse(text, "Completed", "")
            or _safe_parse(text, "Success", "")
            or _safe_parse(text, "Answer", "")
        )
        evidence = _safe_parse(text, "Evidence", "") or _safe_parse(text, "Reason", "")

    completed = _normalize_completion_bool(str(completion_raw))
    if completed is None:
        completed = _normalize_completion_bool(text)
    if completed is None:
        raise ValueError(f"Cannot parse VQA completion response: {text[:300]}")

    return {
        "completed": completed,
        "evidence": evidence,
        "raw_response": text,
    }


def _guess_video_mime_type(video_path: pathlib.Path) -> str:
    mime_type, _encoding = mimetypes.guess_type(str(video_path))
    if mime_type and mime_type.startswith("video/"):
        return mime_type
    return "video/mp4"


def _video_url_content(video_path: pathlib.Path, *, video_source: str) -> dict[str, Any]:
    """Create an OpenAI-compatible full-video content block.

    data_url sends the complete video bytes in the request body.
    file_url sends a file:// URI and only works when the model server can read the same filesystem.
    """
    if video_source == "data_url":
        mime_type = _guess_video_mime_type(video_path)
        encoded = base64.b64encode(video_path.read_bytes()).decode("utf-8")
        url = f"data:{mime_type};base64,{encoded}"
    elif video_source == "file_url":
        url = video_path.resolve().as_uri()
    else:
        raise ValueError(f"Unsupported video source: {video_source}")

    return {
        "type": "video_url",
        "video_url": {
            "url": url,
        },
    }


def _video_to_content_list(
    video_path: pathlib.Path,
    prompt: str,
    *,
    video_source: str,
) -> list[dict[str, Any]]:
    # Important: this sends the complete video, not sampled frames.
    return [
        _video_url_content(video_path, video_source=video_source),
        {"type": "text", "text": prompt},
    ]


def _build_prompt(task_description: str) -> str:
    return f"""Task instruction: {task_description}

You are given the complete robot execution video.

Question: By the end of the video, has the robot successfully completed the task instruction?

Answer in this exact format:
Completed: Yes or No
Evidence: one brief sentence based only on the video.
"""


class RoboFACClient:
    def __init__(
        self,
        *,
        model_name: str,
        model_url: str,
        video_source: str,
        max_tokens: int,
        temperature: float,
        request_timeout: float,
    ) -> None:
        self.model_name = model_name
        self.model_url = model_url.rstrip("/")
        self.video_source = video_source
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.request_timeout = request_timeout

    def generate(self, *, video_path: pathlib.Path, prompt: str) -> str:
        try:
            import httpx
        except ImportError as exc:
            raise RuntimeError("Full-video VQA baseline requires httpx in the evaluation environment.") from exc

        content = _video_to_content_list(
            video_path,
            prompt,
            video_source=self.video_source,
        )
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        timeout = httpx.Timeout(
            connect=min(10.0, self.request_timeout),
            read=self.request_timeout,
            write=30.0,
            pool=10.0,
        )
        with httpx.Client(timeout=timeout) as client:
            response = client.post(f"{self.model_url}/chat/completions", json=payload)
            response.raise_for_status()
            response_json = response.json()
        return response_json["choices"][0]["message"]["content"].strip()


def _generate_check_with_retries(
    *,
    client: RoboFACClient,
    video_path: pathlib.Path,
    prompt: str,
    max_retries: int,
    retry_sleep: float,
    retry_backoff: float,
) -> dict[str, Any]:
    attempt = 0
    delay = retry_sleep
    while True:
        try:
            raw = client.generate(video_path=video_path, prompt=prompt)
            return _parse_vqa_completion_response(raw)
        except Exception as exc:
            attempt += 1
            if attempt > max_retries:
                raise RuntimeError(
                    f"Full-video VQA detector failed after {max_retries + 1} attempts: {exc}"
                ) from exc
            print(
                f"[retry] Full-video VQA detector failed ({type(exc).__name__}: {exc}); "
                f"attempt {attempt}/{max_retries}, sleep={delay:.1f}s",
                file=sys.stderr,
                flush=True,
            )
            time.sleep(delay)
            delay *= retry_backoff


def _robofac_detection(
    *,
    episode: dict[str, Any],
    video_path: pathlib.Path,
    client: RoboFACClient,
    args: argparse.Namespace,
) -> dict[str, Any]:
    task_description = str(episode.get("task_description", ""))
    prompt = _build_prompt(task_description)
    check = _generate_check_with_retries(
        client=client,
        video_path=video_path,
        prompt=prompt,
        max_retries=args.max_retries,
        retry_sleep=args.retry_sleep,
        retry_backoff=args.retry_backoff,
    )

    completed = bool(check["completed"])
    pred_detected = not completed
    check_row = {
        "stage": "full_video_vqa",
        "video_frame": None,
        "status": "ok" if completed else "error",
        "completed": completed,
        "observation": check.get("evidence"),
        "video_input": "full_video",
        "video_source": args.video_source,
        "raw_response": check.get("raw_response"),
    }
    if args.include_prompts:
        check_row["prompt"] = prompt

    if pred_detected:
        return {
            "pred_detected": True,
            "pred_label": "error",
            "pred_error_type": "vqa_task_not_completed",
            "pred_detect_step": None,
            "failed_step_id": None,
            "failed_step_name": None,
            "failed_subgoal": [],
            "failed_goal": task_description,
            "missing_postconditions": [],
            "achieved_subgoals": [],
            "llm_checks": [check_row],
            "notes": "Full-video VQA judged that the task instruction was not completed.",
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
        "llm_checks": [check_row],
        "notes": "Full-video VQA judged that the task instruction was completed.",
    }


def _result_row(
    *,
    record: dict[str, Any],
    episode: dict[str, Any],
    source_json: pathlib.Path,
    video_path: pathlib.Path,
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
        "video_path": str(video_path),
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
    video_path: pathlib.Path | None,
    method: str,
    error: BaseException,
) -> dict[str, Any]:
    return {
        "episode_id": record.get("episode_id"),
        "method": method,
        "task_id": int(record.get("task_id", -1)),
        "source_json": str(source_json) if source_json is not None else record.get("source_json"),
        "video_path": str(video_path) if video_path is not None else record.get("video_path"),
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


def _method_name(model_name: str, tag: str) -> str:
    if tag:
        return tag
    name = pathlib.Path(str(model_name).rstrip("/")).name or "RoboFAC"
    return f"robofac_full_video_vqa/{name}"


def _row_key(row: dict[str, Any]) -> str:
    return f"{row.get('method')}::{row.get('episode_id')}"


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


def _detect_record(
    args: argparse.Namespace,
    record: dict[str, Any],
    client: RoboFACClient,
    method: str,
) -> dict[str, Any]:
    source_json = _resolve_path(record["source_json"])
    video_path = _resolve_path(record.get("video_path"))
    if source_json is None or not source_json.exists():
        raise FileNotFoundError(f"source JSON not found: {record.get('source_json')}")
    if video_path is None or not video_path.exists():
        raise FileNotFoundError(f"video not found: {record.get('video_path')}")
    episode = _read_json(source_json)
    detection = _robofac_detection(
        episode=episode,
        video_path=video_path,
        client=client,
        args=args,
    )
    return _result_row(
        record=record,
        episode=episode,
        source_json=source_json,
        video_path=video_path,
        method=method,
        detection=detection,
    )


def run_robofac_video_baseline(args: argparse.Namespace, output: pathlib.Path) -> tuple[int, int]:
    records = _load_records(args)
    method = _method_name(args.model_name, args.method_tag)
    existing_keys = _load_existing_result_keys(output) if args.resume else set()
    if not args.resume:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("")

    pending: list[tuple[int, dict[str, Any]]] = []
    skipped = 0
    for idx, record in enumerate(records, start=1):
        key = f"{method}::{record.get('episode_id')}"
        if key in existing_keys:
            skipped += 1
            if args.print_examples:
                print(f"[{idx}/{len(records)}] {record.get('episode_id')} skipped existing result")
            continue
        pending.append((idx, record))

    if not pending:
        return 0, skipped

    client = RoboFACClient(
        model_name=args.model_name,
        model_url=args.model_url,
        video_source=args.video_source,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        request_timeout=args.request_timeout,
    )

    written = 0
    write_lock = threading.Lock()

    def run_one(idx_record: tuple[int, dict[str, Any]]) -> dict[str, Any]:
        idx, record = idx_record
        start = time.time()
        source_json = _resolve_path(record.get("source_json"))
        video_path = _resolve_path(record.get("video_path"))
        try:
            row = _detect_record(args, record, client, method)
        except Exception as exc:
            row = _runtime_error_row(
                record=record,
                source_json=source_json,
                video_path=video_path,
                method=method,
                error=exc,
            )
            print(
                f"[error] {record.get('episode_id')} failed after retries: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        row["_progress_idx"] = idx
        row["_elapsed"] = time.time() - start
        return row

    if args.workers <= 1:
        for idx_record in pending:
            row = run_one(idx_record)
            _append_jsonl_row(output, {k: v for k, v in row.items() if not k.startswith("_")}, write_lock)
            written += 1
            if args.print_examples:
                print(
                    f"[{row['_progress_idx']}/{len(records)}] {row['episode_id']} "
                    f"task={row['task_id']} ref_success={row['reference_success']} "
                    f"pred={row['pred_label']} cell={row['confusion_cell']} "
                    f"completed={row['llm_checks'][0].get('completed') if row['llm_checks'] else None} "
                    f"time={row['_elapsed']:.1f}s saved={output}",
                    flush=True,
                )
            if args.sleep:
                time.sleep(args.sleep)
        return written, skipped

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_one, item) for item in pending]
        for future in as_completed(futures):
            row = future.result()
            _append_jsonl_row(output, {k: v for k, v in row.items() if not k.startswith("_")}, write_lock)
            written += 1
            if args.print_examples:
                print(
                    f"[{row['_progress_idx']}/{len(records)}] {row['episode_id']} "
                    f"task={row['task_id']} ref_success={row['reference_success']} "
                    f"pred={row['pred_label']} cell={row['confusion_cell']} "
                    f"completed={row['llm_checks'][0].get('completed') if row['llm_checks'] else None} "
                    f"time={row['_elapsed']:.1f}s saved={output}",
                    flush=True,
                )
    return written, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run RoboFAC-7B as a full-video VQA task-completion baseline."
    )
    parser.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=pathlib.Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model-url", default=DEFAULT_MODEL_URL)
    parser.add_argument(
        "--method-tag",
        default="",
        help="Override the method name written to result rows.",
    )
    parser.add_argument(
        "--video-source",
        choices=("data_url", "file_url"),
        default=DEFAULT_VIDEO_SOURCE,
        help=(
            "How to provide the complete video to the model. "
            "data_url sends base64 video bytes; file_url sends a file:// URI and requires the model server "
            "to access the same filesystem."
        ),
    )
    parser.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--request-timeout", type=float, default=300.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--retry-sleep", type=float, default=2.0)
    parser.add_argument("--retry-backoff", type=float, default=1.5)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--include-prompts", action="store_true")
    parser.add_argument("--print-examples", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing output file and skip episode/method pairs already saved.",
    )

    # Backward-compatible no-op flags from the old sampled-frame/grid script.
    # They are accepted so existing shell commands do not break, but are ignored because this script
    # always sends the complete video.
    parser.add_argument("--frame-interval", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--image-size", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--input-mode", choices=("grid", "images"), default=None, help=argparse.SUPPRESS)
    parser.add_argument("--grid-cols", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--grid-cell-size", type=int, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-frames", type=int, default=None, help=argparse.SUPPRESS)

    args = parser.parse_args()

    output = _resolve_path(args.output)
    assert output is not None
    written, skipped = run_robofac_video_baseline(args, output)
    print(
        f"wrote {written} full-video VQA baseline rows -> {output}"
        + (f" (skipped {skipped} existing rows)" if skipped else "")
    )


if __name__ == "__main__":
    main()
