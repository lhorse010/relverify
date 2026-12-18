from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parents[1]
ROOT = PACKAGE_ROOT.parent
DEFAULT_DATA_ROOT = ROOT / "data" / "generated"
SEMANTIC_EVAL_DATA_ROOT = pathlib.Path(
    os.environ.get("SEMANTIC_EVAL_DATA_ROOT", str(DEFAULT_DATA_ROOT))
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from semantic_eval_client.bootstrap import configure_imports

configure_imports()

DEFAULT_OUTPUT_ROOT = SEMANTIC_EVAL_DATA_ROOT / "plan_spec_fault_rollouts"

from semantic_eval_client.collection.fault_injector import ALL_FAULT_TYPES
from vla_runtime.libero_task_utils import ensure_libero_env_defaults
from vla_runtime.libero_task_utils import ensure_running_in_libero_conda_env


def _resolve_output_root(path: str) -> pathlib.Path:
    output_root = pathlib.Path(path)
    if not output_root.is_absolute():
        output_root = PACKAGE_ROOT / output_root
    return output_root


def _expected_results(cases_per_fault: int, fault_types: list[str], include_clean: bool) -> int:
    n_fault_types = len(fault_types) if fault_types else len(ALL_FAULT_TYPES)
    return cases_per_fault * (n_fault_types + int(include_clean))


def main() -> None:
    ensure_running_in_libero_conda_env(env_name=os.environ.get("SEMANTIC_EVAL_CONDA_ENV", "semantic_eval"))
    ensure_libero_env_defaults()

    parser = argparse.ArgumentParser(
        description="Run PlanSpec fault-injection evaluation for multiple LIBERO tasks."
    )
    parser.add_argument("--host", required=True, help="OpenPI websocket host")
    parser.add_argument("--port", type=int, default=8000, help="OpenPI websocket port")
    parser.add_argument(
        "--task-ids",
        nargs="+",
        type=int,
        default=list(range(10)),
        help="libero_10 task ids to evaluate",
    )
    parser.add_argument("--cases-per-fault", type=int, default=10)
    parser.add_argument(
        "--fault-types",
        nargs="*",
        default=(),
        help="Optional subset of fault types; default uses all configured types",
    )
    parser.add_argument("--include-clean", action="store_true")
    parser.add_argument(
        "--plan-spec-template",
        default="semantic_eval_client/plan_specs/libero_10_task{task_id}_plan_dag_gpt55.json",
        help="PlanSpec path template relative to repo root.",
    )
    parser.add_argument(
        "--output-root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Root directory for per-task outputs",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--skip-complete",
        action="store_true",
        help="Skip a task when its output directory already contains the expected number of JSON results.",
    )
    args = parser.parse_args()

    expected = _expected_results(args.cases_per_fault, args.fault_types, args.include_clean)
    for task_id in args.task_ids:
        output_root = _resolve_output_root(args.output_root)
        out_dir = output_root / "libero_10" / f"task{task_id:02d}"
        existing = len(list(out_dir.glob("*.json"))) if out_dir.exists() else 0
        if args.skip_complete and existing >= expected:
            print(f"[skip] task{task_id:02d}: {existing}/{expected} results -> {out_dir}")
            continue

        plan_spec_path = ROOT / args.plan_spec_template.format(task_id=task_id, task_id02=f"{task_id:02d}")
        if not plan_spec_path.exists():
            raise FileNotFoundError(f"PlanSpec not found: {plan_spec_path}")

        cmd = [
            sys.executable,
            str(PACKAGE_ROOT / "collection" / "collect_plan_spec_fault_rollouts.py"),
            "--args.task-suite",
            "libero_10",
            "--args.task-id",
            str(task_id),
            "--args.host",
            args.host,
            "--args.port",
            str(args.port),
            "--args.plan-spec-path",
            str(plan_spec_path),
            "--args.cases-per-fault",
            str(args.cases_per_fault),
            "--args.output-root",
            str(output_root),
            "--args.seed",
            str(args.seed),
        ]
        if args.fault_types:
            cmd.extend(["--args.fault-types", *args.fault_types])
        if args.include_clean:
            cmd.append("--args.include-clean")

        print(f"[run] task{task_id:02d}: existing={existing}, expected={expected}")
        subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
