from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.libero.generate_abstract_skill_plan_prompt import (
    _dump_json,
    _entities_from_predicates,
    _read_json,
    _strip_json_fence,
)
from vla_runtime.libero_task_utils import ensure_libero_env_defaults, load_task_context


SYSTEM_PROMPT = """You are a robot task relevance compiler for open-world manipulation.

Your job is to select the scene entities that are relevant for completing and verifying a natural-language robot task.

You are not generating a skill plan yet. You are only selecting focus objects.

## Input

You will receive:
- a task id and natural-language task instruction;
- all observed scene entity names from the initial observation or scene graph.

## Output JSON Schema

The root object must contain:

- task: string, copied exactly from the input task.
- task_name: string, copied exactly from the input task_name.
- language: string, copied exactly from the input language.
- focus_objects: string[], selected from observed_entities. These are task-relevant scene entities.
- distractor_entities: string[], observed scene entities that are not needed for this task.
- notes: string[], short notes explaining ambiguous choices.

## Selection Rules

1. Use exact entity names from observed_entities. Do not invent aliases or new symbolic names.
2. Do not include gripper in focus_objects. The runtime keeps gripper automatically.
3. Include every movable object mentioned by the instruction.
4. Include target containers, target surfaces, articulated objects, and spatial landmarks needed to verify the goal.
5. Include an object even if it is not moved when it is needed as a reference, such as a plate in "put X to the right of the plate".
6. Include support surfaces only when they are useful task context for initial-state verification.
7. Put irrelevant observed objects into distractor_entities.
8. If two objects are exchangeable, include both and mention the ambiguity in notes.
9. Output pure JSON only. Do not wrap it in a markdown code block."""


def _context_from_libero(suite: str, task_id: int) -> dict[str, Any]:
    ensure_libero_env_defaults()
    ctx = load_task_context(suite, task_id)
    observed_entities = sorted(_entities_from_predicates(ctx.initial_relations))
    return {
        "suite": ctx.suite,
        "task_id": ctx.task_id,
        "task": ctx.task_key,
        "task_name": ctx.task_name,
        "language": ctx.language,
        "observed_entities": observed_entities,
        "initial_relations": ctx.initial_relations,
    }


def _context_from_task_spec(path: pathlib.Path) -> dict[str, Any]:
    spec = _read_json(path)
    initial_relations = list(spec.get("initial_relations", []))
    observed_entities = sorted(
        set(spec.get("observed_entities", []))
        | set(spec.get("available_entities", []))
        | _entities_from_predicates(initial_relations)
    )
    return {
        "task": spec.get("task", path.stem),
        "task_name": spec.get("task_name", spec.get("task", path.stem)),
        "language": spec.get("language", ""),
        "observed_entities": observed_entities,
        "initial_relations": initial_relations,
    }


def _build_user_prompt(ctx: dict[str, Any]) -> str:
    observed_entities = sorted(set(ctx.get("observed_entities", [])) - {"gripper"})
    return f"""## Task Context

task: {ctx.get("task", "")}
task_name: {ctx.get("task_name", "")}
language: "{ctx.get("language", "")}"

## Observed Scene Entity Names

{_dump_json(observed_entities)}

## Output

Select the task-relevant focus_objects.

Remember:
- Output JSON only.
- Use exact entity names from observed_entities.
- Do not include gripper in focus_objects.
- This step should not generate a plan or scene graph predicates."""


def build_focus_prompt_bundle(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "system": SYSTEM_PROMPT,
        "user": _build_user_prompt(ctx),
        "metadata": {
            "task": ctx.get("task"),
            "task_name": ctx.get("task_name"),
            "language": ctx.get("language"),
            "observed_entities": ctx.get("observed_entities", []),
        },
    }


def focus_selection_json_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "task": {"type": "string"},
            "task_name": {"type": "string"},
            "language": {"type": "string"},
            "focus_objects": {"type": "array", "items": {"type": "string"}},
            "distractor_entities": {"type": "array", "items": {"type": "string"}},
            "notes": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "task",
            "task_name",
            "language",
            "focus_objects",
            "distractor_entities",
            "notes",
        ],
    }


def validate_focus_selection(selection: dict[str, Any], ctx: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in ("task", "task_name", "language", "focus_objects", "distractor_entities"):
        if key not in selection:
            errors.append(f"[schema] missing root field: {key}")
    observed = set(ctx.get("observed_entities", [])) - {"gripper"}
    focus = selection.get("focus_objects", [])
    if not isinstance(focus, list):
        errors.append("[schema] focus_objects must be a list")
        focus = []
    for ent in focus:
        if ent == "gripper":
            errors.append("[focus_objects] gripper is implicit and should not be selected")
        elif ent not in observed:
            errors.append(f"[focus_objects] unknown observed entity: {ent!r}")
    distractors = selection.get("distractor_entities", [])
    if not isinstance(distractors, list):
        errors.append("[schema] distractor_entities must be a list")
        distractors = []
    for ent in distractors:
        if ent not in observed:
            errors.append(f"[distractor_entities] unknown observed entity: {ent!r}")
    overlap = set(focus) & set(distractors)
    if overlap:
        errors.append(f"[schema] entities cannot be both focus and distractor: {sorted(overlap)}")
    if not focus:
        errors.append("[focus_objects] must select at least one entity")
    return errors


def _load_context(args: argparse.Namespace) -> dict[str, Any]:
    if args.context_json:
        return _read_json(args.context_json)
    if args.task_spec:
        return _context_from_task_spec(pathlib.Path(args.task_spec))
    return _context_from_libero(args.suite, args.task_id)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build and validate LLM prompts for task-relevant focus object selection."
    )
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--context-json", help="Open-world task context JSON")
    source.add_argument("--task-spec", help="Existing task spec JSON used only for task metadata")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--prompt-out", help="Where to save prompt bundle JSON; prints to stdout if omitted")
    ap.add_argument("--llm-output", help="LLM focus-selection JSON file to validate")
    ap.add_argument("--focus-out", help="Where to save validated focus-selection JSON")
    args = ap.parse_args()

    ctx = _load_context(args)
    bundle = build_focus_prompt_bundle(ctx)

    if args.llm_output:
        raw = pathlib.Path(args.llm_output).read_text()
        selection = json.loads(_strip_json_fence(raw))
        errors = validate_focus_selection(selection, ctx)
        if errors:
            print("[invalid]")
            for err in errors:
                print(err)
            raise SystemExit(1)
        if args.focus_out:
            out_path = pathlib.Path(args.focus_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(_dump_json(selection) + "\n")
            print(f"[saved] {out_path}")
        else:
            print("[valid]")
            print(_dump_json(selection))
        return

    if args.prompt_out:
        out_path = pathlib.Path(args.prompt_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(_dump_json(bundle) + "\n")
        print(f"[saved] {out_path}")
    else:
        print(_dump_json(bundle))


if __name__ == "__main__":
    main()
