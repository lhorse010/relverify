from __future__ import annotations

import argparse
import json
import pathlib
from collections import defaultdict
from typing import Any


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PACKAGE_ROOT / "metadata" / "reflect_goal_llm_gpt41_results.jsonl"


def _load_rows(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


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


def _safe_ratio(numer: int, denom: int) -> str:
    return "-" if denom == 0 else f"{numer}/{denom}"


def _bucket() -> dict[str, int]:
    return {
        "n": 0,
        "success": 0,
        "unsuccess": 0,
        "pred_detected": 0,
        "err_err": 0,
        "err_ok": 0,
        "ok_err": 0,
        "ok_ok": 0,
    }


def _update(bucket: dict[str, int], row: dict[str, Any]) -> None:
    success = bool(row.get("reference_success"))
    detected = bool(row.get("pred_detected", row.get("pred_label") == "error"))
    bucket["n"] += 1
    if success:
        bucket["success"] += 1
    else:
        bucket["unsuccess"] += 1
    if detected:
        bucket["pred_detected"] += 1
    if not success and detected:
        bucket["err_err"] += 1
    elif not success and not detected:
        bucket["err_ok"] += 1
    elif success and detected:
        bucket["ok_err"] += 1
    else:
        bucket["ok_ok"] += 1


def _print_row(label: str, bucket: dict[str, int]) -> None:
    print(
        f"{label:<28} {bucket['n']:>4} "
        f"{_safe_ratio(bucket['success'], bucket['n']):>9} "
        f"{bucket['unsuccess']:>7} {bucket['pred_detected']:>10} "
        f"{_safe_ratio(bucket['err_err'], bucket['unsuccess']):>9} "
        f"{_safe_ratio(bucket['err_ok'], bucket['unsuccess']):>9} "
        f"{_safe_ratio(bucket['ok_err'], bucket['success']):>9} "
        f"{_safe_ratio(bucket['ok_ok'], bucket['success']):>9}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize detector result JSONL files with success-vs-detection confusion counts."
    )
    parser.add_argument("--input", type=pathlib.Path, default=DEFAULT_INPUT)
    parser.add_argument("--details", action="store_true", help="Print per-task breakdown.")
    args = parser.parse_args()

    input_path = _resolve_path(args.input)
    rows = _load_rows(input_path)
    if not rows:
        raise SystemExit(f"no detector rows found in {input_path}")

    by_method: dict[str, dict[str, int]] = defaultdict(_bucket)
    by_method_task: dict[tuple[str, str], dict[str, int]] = defaultdict(_bucket)
    invalid_rows = 0
    for row in rows:
        if row.get("valid_prediction") is False:
            invalid_rows += 1
            continue
        method = str(row.get("method", "unknown"))
        task_id = int(row.get("task_id", -1))
        task = f"task{task_id:02d}"
        _update(by_method[method], row)
        _update(by_method_task[(method, task)], row)

    print(f"Input: {input_path}")
    if invalid_rows:
        print(f"Skipped invalid/runtime-error rows: {invalid_rows}")
    print()
    print(
        f"{'group':<28} {'N':>4} {'succ':>9} {'unsucc':>7} {'pred_det':>10} "
        f"{'err->err':>9} {'err->ok':>9} {'ok->err':>9} {'ok->ok':>9}"
    )
    for method in sorted(by_method):
        _print_row(method, by_method[method])
        if args.details:
            for (m, task), bucket in sorted(by_method_task.items()):
                if m == method:
                    _print_row(f"  {task}", bucket)


if __name__ == "__main__":
    main()
