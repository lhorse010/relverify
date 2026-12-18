"""Collect PlanSpec rollouts while asking a SAFE/OpenPI server to record policy internals.

This entry point is a thin wrapper around `collect_plan_spec_fault_rollouts.py`.
It keeps the same rollout JSON/MP4/scene-graph collection behavior, but defaults
to a separate output directory and writes SAFE-compatible env records.

The OpenPI server should be the SAFE-modified server started with `--record`.
Each policy request includes `run/*` metadata and `run/save_folder`, so the
server-side `PolicyRecorder` writes policy records next to the env records.
"""
from __future__ import annotations

import dataclasses
import logging

import tyro

from semantic_eval_client.collection.collect_plan_spec_fault_rollouts import Args
from semantic_eval_client.collection.collect_plan_spec_fault_rollouts import PACKAGE_ROOT
from semantic_eval_client.collection.collect_plan_spec_fault_rollouts import SEMANTIC_EVAL_DATA_ROOT
from semantic_eval_client.collection.collect_plan_spec_fault_rollouts import eval_plan_spec_fault_injection


DEFAULT_OUTPUT_ROOT = SEMANTIC_EVAL_DATA_ROOT / "plan_spec_test_rollouts"
DEFAULT_SAFE_RECORD_ROOT = SEMANTIC_EVAL_DATA_ROOT / "safe_policy_records_new" / "libero_10"


@dataclasses.dataclass
class SafeArgs(Args):
    output_root: str = str(DEFAULT_OUTPUT_ROOT)
    safe_record_root: str | None = str(DEFAULT_SAFE_RECORD_ROOT)
    safe_run_note: str = "planspec_safe_records"
    save_safe_env_records: bool = True


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    eval_plan_spec_fault_injection(tyro.cli(SafeArgs))
