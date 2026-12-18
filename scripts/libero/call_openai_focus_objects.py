from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.libero.generate_abstract_skill_plan_prompt import _dump_json
from scripts.libero.generate_focus_object_prompt import (
    _load_context,
    build_focus_prompt_bundle,
    focus_selection_json_schema,
    validate_focus_selection,
)


DEFAULT_MODEL = "gpt-5.5"
DEFAULT_OPENROUTER_MODEL = "openai/gpt-5.5"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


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


def _call_openai_json(
    bundle: dict[str, Any],
    schema_name: str,
    schema: dict[str, Any],
    model: str,
    reasoning_effort: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Missing OpenAI Python SDK. Install it with: pip install openai") from exc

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
                "name": schema_name,
                "strict": True,
                "schema": schema,
            }
        },
    )
    return json.loads(_extract_output_text(response))


def _call_openrouter_json(
    bundle: dict[str, Any],
    schema_name: str,
    schema: dict[str, Any],
    model: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise SystemExit("Missing OpenAI Python SDK. Install it with: pip install openai") from exc

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise SystemExit("OPENROUTER_API_KEY is not set")

    client = OpenAI(
        base_url=OPENROUTER_BASE_URL,
        api_key=api_key,
        default_headers={
            "HTTP-Referer": "https://github.com/",
            "X-Title": "vla-retry-focus-objects",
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
                "name": schema_name,
                "strict": True,
                "schema": schema,
            },
        },
    )
    content = completion.choices[0].message.content
    if not content:
        raise RuntimeError("OpenRouter returned an empty message content")
    return json.loads(content)


def call_focus_selection(
    bundle: dict[str, Any],
    provider: str,
    model: str,
    reasoning_effort: str,
    max_output_tokens: int,
) -> dict[str, Any]:
    schema = focus_selection_json_schema()
    if provider == "openrouter":
        return _call_openrouter_json(
            bundle=bundle,
            schema_name="focus_object_selection",
            schema=schema,
            model=model,
            max_output_tokens=max_output_tokens,
        )
    return _call_openai_json(
        bundle=bundle,
        schema_name="focus_object_selection",
        schema=schema,
        model=model,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
    )


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Call an LLM API to select task-relevant focus objects."
    )
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--context-json", help="Open-world task context JSON")
    source.add_argument("--task-spec", help="Existing task spec JSON used only for task metadata")
    ap.add_argument("--suite", default="libero_10")
    ap.add_argument("--task-id", type=int, default=0)
    ap.add_argument(
        "--provider",
        default="openai",
        choices=("openai", "openrouter"),
        help="API provider. openai uses Responses API; openrouter uses Chat Completions.",
    )
    ap.add_argument("--model", default=None)
    ap.add_argument(
        "--reasoning-effort",
        default="medium",
        choices=("low", "medium", "high", "xhigh"),
    )
    ap.add_argument("--max-output-tokens", type=int, default=2048)
    ap.add_argument("--raw-out", help="Optional path to save raw model output before local validation")
    ap.add_argument("--focus-out", required=True, help="Where to save the validated focus-selection JSON")
    args = ap.parse_args()

    ctx = _load_context(args)
    bundle = build_focus_prompt_bundle(ctx)
    model = args.model or (DEFAULT_OPENROUTER_MODEL if args.provider == "openrouter" else DEFAULT_MODEL)
    selection = call_focus_selection(
        bundle=bundle,
        provider=args.provider,
        model=model,
        reasoning_effort=args.reasoning_effort,
        max_output_tokens=args.max_output_tokens,
    )

    if args.raw_out:
        raw_path = pathlib.Path(args.raw_out)
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path.write_text(_dump_json(selection) + "\n")
        print(f"[raw saved] {raw_path}")

    errors = validate_focus_selection(selection, ctx)
    if errors:
        print("[invalid]")
        for err in errors:
            print(err)
        raise SystemExit(1)

    out_path = pathlib.Path(args.focus_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_dump_json(selection) + "\n")
    print(f"[saved] {out_path}")


if __name__ == "__main__":
    main()
