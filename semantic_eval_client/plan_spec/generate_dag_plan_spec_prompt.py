from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT.parent))

from semantic_eval_client.bootstrap import configure_imports

configure_imports()

from vla_runtime.libero_task_utils import ensure_libero_env_defaults, load_task_context
from vla_runtime.task_monitor import parse_predicate


ALLOWED_PREDICATES = {
    "on",
    "inside",
    "grasped",
    "near",
    "right_of",
    "left_of",
    "state",
}


SYSTEM_PROMPT = """You are a robot task specification compiler. Your job is to convert a natural-language manipulation task into a predicate-grounded task-plan DAG for runtime verification of a black-box VLA policy.

You are not controlling the robot and you are not generating low-level actions. You only generate a structured, checkable symbolic specification.

## Scene Graph Predicate DSL

You may only use the following predicate types:

- on(obj, surface): obj is on surface.
- inside(obj, container): obj is inside container.
- grasped(gripper, obj): the gripper is holding obj.
- near(a, b): a is near b.
- right_of(a, b): a is to the right of b.
- left_of(a, b): a is to the left of b.
- state(entity, open): a door, drawer, stove, or other articulated entity is open/on.
- state(entity, closed): a door, drawer, stove, or other articulated entity is closed/off.

Do not use any predicate type that is not listed above. Do not write natural-language sentences as conditions.

## Argument Constraints

- Only use object, surface, container, and articulated-entity names from the input.
- Always write the gripper as gripper.
- Do not invent new objects, regions, predicate types, or symbolic names.
- Do not use any state(gripper, value), including open, closed, or transitioning. Gripper open/closed is a low-level resource state, not a task-semantic condition.

## PlanSpec DAG JSON Schema

The root object must contain:

- task: string, copied exactly from the input task.
- task_name: string, copied exactly from the input task_name.
- language: string, copied exactly from the input language.
- plan_type: the exact string "task_plan_dag".
- task_relevant_entities: string[], selected from the available entity names.
- allowed_predicates: string[], the predicate types actually used by this plan.
- notes: string[], short notes explaining design choices.
- steps: array, the high-level action specification nodes.
- dependencies: array, directed dependency edges between steps.

Each step must contain:

- id: integer, contiguous from 0.
- name: string, snake_case, for example pick_up_alphabet_soup.
- skill: string, an abstract skill name. Prefer pick_up, place_in, place_on, open, close, turn_on, move_near.
- arguments: string[], skill arguments. Every argument must be a known entity.
- description: string, one short English sentence.
- precondition: string[], positive predicates that should hold before executing this skill.
- effect: string[], expected scene-graph changes. Each item must start with + or -, for example +grasped(gripper, cup_1).
- postcondition: string[], positive predicates that should hold after this skill is completed.

Each dependency must contain:

- from: integer, predecessor step id.
- to: integer, successor step id.
- reason: string, short explanation of the semantic dependency.

The dependencies must form a directed acyclic graph. If two steps are exchangeable, independent, or can happen in either order, do not add a dependency edge between them. Different topological orderings of the DAG are all valid executions.

## Design Rules

1. Generate one task-plan DAG, not a single forced linear sequence.
2. The plan should cover the main causal structure from the current observed state to the task goal implied by the language instruction.
3. Each step should represent one observable semantic action, such as pick_up(x), place_in(x, y), place_on(x, y), open(y), or close(y).
4. First bind the task-relevant entities from the available entity names, then write the DAG over those entities.
5. Keep preconditions minimal. Include only conditions that are truly required for the skill.
6. Postconditions should capture the key semantic result of the skill. The runtime monitor uses postconditions to decide when the step has completed.
7. Effects should describe expected scene-graph changes using +predicate and -predicate. Effects are event evidence and may occur before the postcondition becomes true; do not assume all effects occur in the same frame.
8. Add a dependency edge only when the predecessor's semantic result is required before the successor can validly occur. Do not add edges merely because a linear demonstration might show that order.
9. If the task has two independent target objects or exchangeable placements, use separate nodes without an edge unless the language imposes an order.
10. Do not add requirements that cannot be checked from the scene graph, such as "the robot understands the task", "the path is collision-free", or "the motion is smooth".
11. Do not generate low-level robot commands such as move x/y/z, rotate wrist, or close gripper by 0.02.
12. Do not use gripper open/closed as a precondition, effect, or postcondition. Use grasped(gripper, obj) for holding and release semantics.
13. Output pure JSON only. Do not wrap it in a markdown code block. Do not include any explanatory text outside the JSON."""


def _read_json(path: str | pathlib.Path) -> Any:
    return json.loads(pathlib.Path(path).read_text())


def _dump_json(data: Any) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


def _strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _predicate_args(pred: str) -> list[str]:
    parsed = parse_predicate(pred)
    return list(parsed.args)


def _entities_from_predicates(predicates: list[str]) -> set[str]:
    out: set[str] = set()
    state_values = {"open", "closed", "transitioning"}
    for raw in predicates:
        pred = raw.strip()
        if pred.startswith(("+", "-")):
            pred = pred[1:].strip()
        try:
            out.update(arg for arg in _predicate_args(pred) if arg not in state_values)
        except ValueError:
            continue
    return out


def _context_from_libero(suite: str, task_id: int) -> dict[str, Any]:
    ensure_libero_env_defaults()
    ctx = load_task_context(suite, task_id)
    return {
        "suite": ctx.suite,
        "task_id": ctx.task_id,
        "task": ctx.task_key,
        "task_name": ctx.task_name,
        "language": ctx.language,
        "observed_entities": sorted(_entities_from_predicates(ctx.initial_relations) | {"gripper"}),
        "initial_relations": ctx.initial_relations,
    }


def _context_from_task_spec(path: pathlib.Path) -> dict[str, Any]:
    spec = _read_json(path)
    return {
        "task": spec.get("task", path.stem),
        "task_name": spec.get("task_name", spec.get("task", path.stem)),
        "language": spec.get("language", ""),
        "observed_entities": spec.get("observed_entities", spec.get("focus_objects", [])),
        "initial_relations": spec.get("initial_relations", []),
    }


def _build_user_prompt(ctx: dict[str, Any]) -> str:
    initial_relations = list(ctx.get("initial_relations", []))
    entity_names = sorted(
        set(ctx.get("available_entities", []))
        | set(ctx.get("observed_entities", []))
        | _entities_from_predicates(initial_relations)
        | {"gripper"}
    )
    focus_objects = sorted(set(ctx.get("focus_objects", [])))
    focus_block = ""
    if focus_objects:
        focus_block = f"""
## Task-Relevant Entity Selection From Previous Step

focus_objects:
{_dump_json(focus_objects)}
"""
    return f"""## Task Context

task: {ctx.get("task", "")}
task_name: {ctx.get("task_name", "")}
language: "{ctx.get("language", "")}"

## Available Entity Names

{_dump_json(entity_names)}

{focus_block}

## Projected Initial Scene Graph Predicates

{_dump_json(initial_relations)}

## Output

Generate the PlanSpec DAG JSON for this task.

Remember:
- Output JSON only.
- steps are DAG nodes, not necessarily a forced linear order.
- dependencies are directed prerequisite edges and must be acyclic.
- Omit a dependency when two steps are semantically exchangeable.
- Infer the intended goal from the language instruction; do not assume access to a demonstration trace.
- Use the focus_objects as the task-relevant scene context when they are provided.
- You may use supporting surfaces, containers, landmarks, articulated entities, and gripper when they appear in the available entity names or projected initial scene graph.
- Use only entity names from the input and predicate types from the allowed DSL.
- Do not generate a complete abstract world model."""


def build_prompt_bundle(ctx: dict[str, Any]) -> dict[str, Any]:
    return {
        "system": SYSTEM_PROMPT,
        "user": _build_user_prompt(ctx),
        "metadata": {
            "task": ctx.get("task"),
            "task_name": ctx.get("task_name"),
            "language": ctx.get("language"),
            "observed_entities": ctx.get("observed_entities", []),
            "focus_objects": ctx.get("focus_objects", []),
            "plan_type": "task_plan_dag",
        },
    }


def plan_spec_json_schema() -> dict[str, Any]:
    predicate = {"type": "string"}
    step = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "id": {"type": "integer"},
            "name": {"type": "string"},
            "skill": {"type": "string"},
            "arguments": {"type": "array", "items": {"type": "string"}},
            "description": {"type": "string"},
            "precondition": {"type": "array", "items": predicate},
            "effect": {"type": "array", "items": predicate},
            "postcondition": {"type": "array", "items": predicate},
        },
        "required": [
            "id",
            "name",
            "skill",
            "arguments",
            "description",
            "precondition",
            "effect",
            "postcondition",
        ],
    }
    dependency = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "from": {"type": "integer"},
            "to": {"type": "integer"},
            "reason": {"type": "string"},
        },
        "required": ["from", "to", "reason"],
    }
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "task": {"type": "string"},
            "task_name": {"type": "string"},
            "language": {"type": "string"},
            "plan_type": {"type": "string", "enum": ["task_plan_dag"]},
            "task_relevant_entities": {"type": "array", "items": {"type": "string"}},
            "allowed_predicates": {
                "type": "array",
                "items": {"type": "string", "enum": sorted(ALLOWED_PREDICATES)},
            },
            "notes": {"type": "array", "items": {"type": "string"}},
            "steps": {"type": "array", "items": step},
            "dependencies": {"type": "array", "items": dependency},
        },
        "required": [
            "task",
            "task_name",
            "language",
            "plan_type",
            "task_relevant_entities",
            "allowed_predicates",
            "notes",
            "steps",
            "dependencies",
        ],
    }


def _validate_predicate(
    raw: str,
    field: str,
    step_id: int,
    known_entities: set[str],
    errors: list[str],
    allow_effect_prefix: bool = False,
) -> str | None:
    pred = raw.strip()
    if allow_effect_prefix:
        if not pred.startswith(("+", "-")):
            errors.append(f"[step {step_id}] {field} must start with + or -: {raw!r}")
            return None
        pred = pred[1:].strip()
    elif pred.startswith(("+", "-")):
        errors.append(f"[step {step_id}] {field} must be a positive predicate without +/-: {raw!r}")
        pred = pred[1:].strip()
    if "transitioning" in pred:
        errors.append(f"[step {step_id}] {field} uses forbidden transitioning state: {raw!r}")
    try:
        parsed = parse_predicate(pred)
    except ValueError as exc:
        errors.append(f"[step {step_id}] {field} invalid predicate {raw!r}: {exc}")
        return None
    if parsed.kind not in ALLOWED_PREDICATES:
        errors.append(f"[step {step_id}] {field} uses unsupported predicate kind {parsed.kind!r}: {raw!r}")
    if parsed.kind == "state" and parsed.args[:1] == ("gripper",):
        errors.append(f"[step {step_id}] {field} uses forbidden gripper state predicate: {raw!r}")
    for arg in parsed.args:
        if arg not in known_entities and arg not in {"open", "closed"}:
            errors.append(f"[step {step_id}] {field} uses unknown entity/value {arg!r}: {raw!r}")
    return parsed.kind


def _validate_dependencies(plan: dict[str, Any], errors: list[str]) -> None:
    steps = plan.get("steps", [])
    step_ids = {int(step.get("id")) for step in steps if isinstance(step, dict) and "id" in step}
    deps = plan.get("dependencies")
    if not isinstance(deps, list):
        errors.append("[schema] dependencies must be a list")
        return
    seen_edges: set[tuple[int, int]] = set()
    successors: dict[int, set[int]] = {step_id: set() for step_id in step_ids}
    indegree: dict[int, int] = {step_id: 0 for step_id in step_ids}
    for idx, edge in enumerate(deps):
        if not isinstance(edge, dict):
            errors.append(f"[dependency {idx}] must be an object")
            continue
        if "from" not in edge or "to" not in edge:
            errors.append(f"[dependency {idx}] missing from/to")
            continue
        src = int(edge["from"])
        dst = int(edge["to"])
        if src not in step_ids:
            errors.append(f"[dependency {idx}] unknown source step id: {src}")
        if dst not in step_ids:
            errors.append(f"[dependency {idx}] unknown target step id: {dst}")
        if src == dst:
            errors.append(f"[dependency {idx}] self-loop is not allowed: {src} -> {dst}")
        if (src, dst) in seen_edges:
            errors.append(f"[dependency {idx}] duplicate edge: {src} -> {dst}")
        seen_edges.add((src, dst))
        if src in step_ids and dst in step_ids and src != dst:
            successors[src].add(dst)
            indegree[dst] += 1
        if not str(edge.get("reason", "")).strip():
            errors.append(f"[dependency {idx}] reason must be non-empty")

    queue = sorted(step_id for step_id, degree in indegree.items() if degree == 0)
    visited: list[int] = []
    while queue:
        step_id = queue.pop(0)
        visited.append(step_id)
        for nxt in sorted(successors[step_id]):
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if len(visited) != len(step_ids):
        errors.append("[schema] dependencies must form a DAG; cycle detected")


def validate_plan_spec(plan: dict[str, Any], ctx: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    for key in ("task", "task_name", "language", "task_relevant_entities", "steps", "dependencies"):
        if key not in plan:
            errors.append(f"[schema] missing root field: {key}")
    if plan.get("plan_type") != "task_plan_dag":
        errors.append("[schema] plan_type must be 'task_plan_dag'")
    if not isinstance(plan.get("steps"), list) or not plan.get("steps"):
        errors.append("[schema] steps must be a non-empty list")
        return errors

    context_relations = list(ctx.get("initial_relations", []))
    known_entities = _entities_from_predicates(context_relations) | {"gripper"}
    known_entities |= set(ctx.get("available_entities", [])) | set(ctx.get("observed_entities", []))
    for ent in plan.get("task_relevant_entities", []):
        if ent not in known_entities:
            errors.append(f"[schema] task_relevant_entities uses unknown entity: {ent!r}")
    used_predicates: set[str] = set()
    for expected_id, step in enumerate(plan["steps"]):
        if not isinstance(step, dict):
            errors.append(f"[schema] step {expected_id} must be an object")
            continue
        sid = step.get("id", expected_id)
        if sid != expected_id:
            errors.append(f"[schema] step id must be contiguous; expected {expected_id}, got {sid!r}")
        for key in ("name", "skill", "arguments", "description", "precondition", "effect", "postcondition"):
            if key not in step:
                errors.append(f"[step {expected_id}] missing field: {key}")
        if not re.match(r"^[a-z][a-z0-9_]*$", str(step.get("name", ""))):
            errors.append(f"[step {expected_id}] name should be snake_case: {step.get('name')!r}")
        for arg in step.get("arguments", []):
            if arg not in known_entities:
                errors.append(f"[step {expected_id}] argument uses unknown entity: {arg!r}")
        for field in ("precondition", "postcondition"):
            values = step.get(field, [])
            if not isinstance(values, list):
                errors.append(f"[step {expected_id}] {field} must be a list")
                continue
            for value in values:
                kind = _validate_predicate(str(value), field, expected_id, known_entities, errors)
                if kind:
                    used_predicates.add(kind)
        values = step.get("effect", [])
        if not isinstance(values, list):
            errors.append(f"[step {expected_id}] effect must be a list")
            continue
        for value in values:
            kind = _validate_predicate(str(value), "effect", expected_id, known_entities, errors, allow_effect_prefix=True)
            if kind:
                used_predicates.add(kind)

    declared = set(plan.get("allowed_predicates", []))
    extra_declared = declared - ALLOWED_PREDICATES
    if extra_declared:
        errors.append(f"[schema] allowed_predicates contains unsupported kinds: {sorted(extra_declared)}")
    missing_declared = used_predicates - declared
    if declared and missing_declared:
        errors.append(f"[schema] allowed_predicates misses used kinds: {sorted(missing_declared)}")
    _validate_dependencies(plan, errors)
    return errors


def _load_context(args: argparse.Namespace) -> dict[str, Any]:
    if args.context_json:
        return _read_json(args.context_json)
    if args.task_spec:
        return _context_from_task_spec(pathlib.Path(args.task_spec))
    return _context_from_libero(args.suite, args.task_id)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build and validate LLM prompts for DAG PlanSpec generation."
    )
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--context-json", help="Task context JSON from collect_libero_task_context.py")
    source.add_argument("--task-spec", help="Existing task spec JSON used only for task metadata")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument("--prompt-out", help="Where to save prompt bundle JSON; prints to stdout if omitted")
    ap.add_argument("--llm-output", help="LLM DAG PlanSpec JSON file to validate")
    ap.add_argument("--plan-out", help="Where to save validated DAG PlanSpec JSON")
    args = ap.parse_args()

    ctx = _load_context(args)
    bundle = build_prompt_bundle(ctx)

    if args.llm_output:
        raw = pathlib.Path(args.llm_output).read_text()
        plan = json.loads(_strip_json_fence(raw))
        errors = validate_plan_spec(plan, ctx)
        if errors:
            print("[invalid]")
            for err in errors:
                print(err)
            raise SystemExit(1)
        if args.plan_out:
            out_path = pathlib.Path(args.plan_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(_dump_json(plan) + "\n")
            print(f"[saved] {out_path}")
        else:
            print("[valid]")
            print(_dump_json(plan))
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
