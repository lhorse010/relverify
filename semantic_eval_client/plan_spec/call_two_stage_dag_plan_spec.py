from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT.parent))

from semantic_eval_client.bootstrap import configure_imports

configure_imports()

from scripts.libero.call_openai_focus_objects import call_focus_selection
from scripts.libero.generate_focus_object_prompt import (
    _context_from_libero,
    build_focus_prompt_bundle,
    validate_focus_selection,
)
from scripts.libero.project_focus_scene_graph import build_projected_context

from semantic_eval_client.plan_spec.generate_dag_plan_spec_prompt import (
    _dump_json,
    _entities_from_predicates,
    build_prompt_bundle,
    plan_spec_json_schema,
    validate_plan_spec,
)


DEFAULT_MODEL = "gpt-5.5"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-5.5"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_ARTIFACT_DIR = PACKAGE_ROOT / "data" / "plan_spec_generation"
DEFAULT_PLAN_DIR = PACKAGE_ROOT / "plan_specs"


def _model_tag(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", model).strip("_").lower()


def _extract_output_text(response: Any) -> str:
    text = getattr(response, "output_text", None)
    if text:
        return text
    chunks: list[str] = []
    for item in getattr(response, "output", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        for part in getattr(item, "content", []) or []:
            if getattr(part, "type", None) == "output_text":
                chunks.append(getattr(part, "text", ""))
            elif getattr(part, "type", None) == "refusal":
                raise RuntimeError(f"model refused: {getattr(part, 'refusal', '')}")
    if not chunks:
        raise RuntimeError("no output_text found in OpenAI response")
    return "".join(chunks)


def _call_openai_dag(
    bundle: dict[str, Any],
    model: str,
    reasoning_effort: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit(
            "Missing OpenAI Python SDK. Install it in this environment, for example: "
            "pip install openai"
        ) from exc

    client = OpenAI()
    response = client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": bundle["system"]},
            {"role": "user", "content": bundle["user"]},
        ],
        reasoning={"effort": reasoning_effort},
        max_output_tokens=max_output_tokens,
        text={
            "format": {
                "type": "json_schema",
                "name": "dag_plan_spec",
                "strict": True,
                "schema": plan_spec_json_schema(),
            }
        },
    )
    return json.loads(_extract_output_text(response))


def _call_openrouter_dag(
    bundle: dict[str, Any],
    model: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit(
            "Missing OpenAI Python SDK. Install it in this environment, for example: "
            "pip install openai"
        ) from exc

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set")

    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "vla-retry-dag-plan-spec",
        },
    )
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": bundle["system"]},
            {"role": "user", "content": bundle["user"]},
        ],
        max_tokens=max_output_tokens,
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "dag_plan_spec",
                "strict": True,
                "schema": plan_spec_json_schema(),
            },
        },
    )
    content = completion.choices[0].message.content
    if not content:
        raise RuntimeError("OpenRouter returned an empty message content")
    return json.loads(content)


def _call_plan(
    bundle: dict[str, Any],
    provider: str,
    model: str,
    reasoning_effort: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    if provider == "openrouter":
        return _call_openrouter_dag(
            bundle=bundle,
            model=model,
            max_output_tokens=max_output_tokens,
        )
    return _call_openai_dag(
        bundle=bundle,
        model=model,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
    )


def _write_json(path: pathlib.Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(_dump_json(data) + "\n")
    print(f"[saved] {path}")


def _trace_observed_entities(trace: dict[str, Any]) -> list[str]:
    relations: list[str] = []
    relations.extend(str(item) for item in trace.get("initial_relations", []) or [])
    relations.extend(str(item) for item in trace.get("final_relations", []) or [])
    for item in trace.get("transitions", []) or []:
        change = item.get("change") if isinstance(item, dict) else None
        if change:
            relations.append(str(change))
    return sorted(_entities_from_predicates(relations) | {"gripper"})


def _trace_pattern(args: argparse.Namespace, task_id: int) -> str:
    return args.trace_glob or f"task{task_id:02d}_demo_*.json"


def _load_trace_initial_relations(
    trace_dir: pathlib.Path,
    pattern: str,
    task_id: int,
    required: bool,
) -> tuple[list[str], list[str]] | None:
    candidates = sorted(trace_dir.glob(pattern))
    if not candidates:
        if required:
            raise SystemExit(f"no trace files found under {trace_dir} with pattern {pattern!r}")
        return None
    trace = json.loads(candidates[0].read_text())
    print(f"[task {task_id}] using annotator initial_relations from {candidates[0]}")
    return list(trace.get("initial_relations", [])), _trace_observed_entities(trace)


def _load_bundled_initial_relations(args: argparse.Namespace, task_id: int) -> tuple[list[str], list[str] | None] | None:
    path = (
        PACKAGE_ROOT
        / "data"
        / "annotator_initial_scene_graphs"
        / args.suite
        / f"task{task_id:02d}_initial_scene_graph.json"
    )
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    print(f"[task {task_id}] using bundled annotator initial_relations from {path}")
    return (
        list(data.get("initial_relations") or data.get("initial_scene_graph") or []),
        list(data.get("available_entities") or data.get("object_list") or []) or None,
    )


def _load_initial_relations(args: argparse.Namespace, task_id: int) -> tuple[list[str] | None, list[str] | None]:
    if args.trace_json:
        if len(args.task_ids) != 1:
            raise SystemExit("--trace-json can only be used with exactly one --task-ids value")
        trace = json.loads(pathlib.Path(args.trace_json).read_text())
        print(f"[task {task_id}] using annotator initial_relations from {args.trace_json}")
        return list(trace.get("initial_relations", [])), _trace_observed_entities(trace)
    pattern = _trace_pattern(args, task_id)
    if args.trace_dir_template:
        trace_dir = pathlib.Path(
            args.trace_dir_template.format(task_id=task_id, task_id02=f"{task_id:02d}")
        )
        return _load_trace_initial_relations(trace_dir, pattern, task_id, required=True)
    if args.no_auto_trace:
        return None, None
    bundled = _load_bundled_initial_relations(args, task_id)
    if bundled is not None:
        return bundled
    trace_dir = PACKAGE_ROOT.parent / "sg_outputs" / f"{args.suite}_task{task_id:02d}"
    return _load_trace_initial_relations(trace_dir, pattern, task_id, required=False)


def _with_initial_relations(
    ctx: dict[str, Any],
    initial_relations: list[str] | None,
    observed_entities: list[str] | None,
) -> dict[str, Any]:
    if initial_relations is None:
        return ctx
    updated = dict(ctx)
    updated["initial_relations"] = list(initial_relations)
    updated["observed_entities"] = sorted(
        _entities_from_predicates(initial_relations)
        | set(observed_entities or [])
        | {"gripper"}
    )
    return updated


def run_task(args: argparse.Namespace, task_id: int) -> pathlib.Path:
    focus_model = args.focus_model or args.model or (
        DEFAULT_OPENROUTER_MODEL if args.provider == "openrouter" else DEFAULT_MODEL
    )
    plan_model = args.plan_model or args.model or (
        DEFAULT_OPENROUTER_MODEL if args.provider == "openrouter" else DEFAULT_MODEL
    )
    tag = args.tag or ("dag_gpt55" if plan_model == DEFAULT_MODEL else f"dag_{_model_tag(plan_model)}")

    ctx = _context_from_libero(args.suite, task_id)
    initial_relations, observed_entities = _load_initial_relations(args, task_id)
    ctx = _with_initial_relations(ctx, initial_relations, observed_entities)
    artifact_dir = pathlib.Path(args.artifact_dir) / f"task{task_id}"
    plan_out = pathlib.Path(args.plan_out) if args.plan_out and len(args.task_ids) == 1 else (
        pathlib.Path(args.plan_dir) / f"{ctx['task']}_plan_{tag}.json"
    )

    focus_bundle = build_focus_prompt_bundle(ctx)
    if args.save_prompts:
        _write_json(artifact_dir / f"{tag}_focus_prompt.json", focus_bundle)
    focus_selection = call_focus_selection(
        bundle=focus_bundle,
        provider=args.provider,
        model=focus_model,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.focus_max_output_tokens,
    )
    _write_json(artifact_dir / f"{tag}_focus_raw.json", focus_selection)
    focus_errors = validate_focus_selection(focus_selection, ctx)
    if focus_errors:
        print("[invalid focus selection]")
        for err in focus_errors:
            print(err)
        raise SystemExit(1)

    projected_ctx = build_projected_context(ctx, focus_selection, initial_relations=initial_relations)
    _write_json(artifact_dir / f"{tag}_projected_context.json", projected_ctx)

    plan_bundle = build_prompt_bundle(projected_ctx)
    if args.save_prompts:
        _write_json(artifact_dir / f"{tag}_plan_prompt.json", plan_bundle)
    plan = _call_plan(
        bundle=plan_bundle,
        provider=args.provider,
        model=plan_model,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.plan_max_output_tokens,
    )
    _write_json(artifact_dir / f"{tag}_raw_plan.json", plan)
    plan_errors = validate_plan_spec(plan, projected_ctx)
    if plan_errors:
        print("[invalid DAG plan spec]")
        for err in plan_errors:
            print(err)
        raise SystemExit(1)
    _write_json(plan_out, plan)
    return plan_out


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Run two LLM calls: focus-object selection, then DAG PlanSpec generation."
    )
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task-ids", nargs="+", type=int, default=[0])
    ap.add_argument(
        "--provider",
        default="openai",
        choices=("openai", "openrouter"),
        help="API provider. openai uses Responses API; openrouter uses Chat Completions.",
    )
    ap.add_argument("--model", default=None, help="Model for both LLM calls unless overridden")
    ap.add_argument("--focus-model", default=None)
    ap.add_argument("--plan-model", default=None)
    ap.add_argument(
        "--openrouter-api-key",
        default=None,
        help="OpenRouter API key. Used only for this process; prefer environment variables for shared machines.",
    )
    ap.add_argument(
        "--reasoning-effort",
        default="medium",
        choices=("low", "medium", "high", "xhigh"),
    )
    ap.add_argument("--focus-max-output-tokens", type=int, default=2048)
    ap.add_argument("--plan-max-output-tokens", type=int, default=4096)
    ap.add_argument("--artifact-dir", default=str(DEFAULT_ARTIFACT_DIR))
    ap.add_argument("--plan-dir", default=str(DEFAULT_PLAN_DIR))
    ap.add_argument("--plan-out", help="Single-task output path for the validated DAG PlanSpec")
    ap.add_argument("--trace-json", help="Single trace JSON whose annotator-generated initial_relations should be projected")
    ap.add_argument(
        "--trace-dir-template",
        help="Batch trace dir template, for example sg_outputs/libero_10_task{task_id02}",
    )
    ap.add_argument(
        "--trace-glob",
        help="Trace glob inside each trace dir. Defaults to task{task_id02}_demo_*.json",
    )
    ap.add_argument(
        "--no-auto-trace",
        action="store_true",
        help=(
            "Disable automatic use of sg_outputs/<suite>_taskXX demo traces. "
            "By default, bundled semantic_eval_client/data initial scene graphs "
            "or local traces replace the raw BDDL-derived initial relations."
        ),
    )
    ap.add_argument("--tag", help="Filename tag for saved artifacts")
    ap.add_argument("--save-prompts", action="store_true")
    args = ap.parse_args()

    if args.openrouter_api_key:
        os.environ["OPENROUTER_API_KEY"] = args.openrouter_api_key

    if args.plan_out and len(args.task_ids) != 1:
        raise SystemExit("--plan-out can only be used with exactly one --task-ids value")

    outputs = []
    for task_id in args.task_ids:
        print(f"[task {task_id}] running two-stage DAG PlanSpec generation")
        outputs.append(run_task(args, task_id))
    print("[done]")
    for path in outputs:
        print(path)


if __name__ == "__main__":
    main()
