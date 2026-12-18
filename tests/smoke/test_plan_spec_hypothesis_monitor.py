#!/usr/bin/env python3
"""Smoke checks for the tolerant interpretation-set PlanSpec monitor."""

from pathlib import Path
import sys


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vla_runtime.plan_spec_hypothesis_monitor import EffectTriggeredHypothesisMonitor
from vla_runtime.plan_spec_monitor import PlanStep
from vla_runtime.task_monitor import parse_predicate


def pred(value: str):
    return parse_predicate(value)


def step(
    step_id: int,
    *,
    pre: tuple[str, ...] = (),
    add: tuple[str, ...] = (),
    delete: tuple[str, ...] = (),
    post: tuple[str, ...] = (),
) -> PlanStep:
    return PlanStep(
        id=step_id,
        name=f"step_{step_id}",
        skill="",
        arguments=[],
        precondition={pred(item) for item in pre},
        effect_add={pred(item) for item in add},
        effect_del={pred(item) for item in delete},
        postcondition={pred(item) for item in post},
    )


def test_partial_effect_and_delayed_postcondition() -> None:
    monitor = EffectTriggeredHypothesisMonitor(
        [
            step(
                0,
                pre=("on(can,table)",),
                add=("grasped(can,gripper)",),
                delete=("on(can,table)",),
                post=("grasped(can,gripper)",),
            )
        ],
        [],
        [pred("grasped(can,gripper)")],
    )
    monitor.initialize(["on(can,table)"])

    report = monitor.update(
        0,
        ["on(can,table)"],
        ["grasped(can,gripper)", "on(can,table)"],
    )
    assert report.valid_prefix
    assert report.definitely_completed_step_ids == [0]
    assert monitor.finalize(["grasped(can,gripper)"]).conformant


def test_repeated_completed_effect_is_a_noop() -> None:
    monitor = EffectTriggeredHypothesisMonitor(
        [step(0, add=("inside(can,basket)",), post=("inside(can,basket)",))],
        [],
        [pred("inside(can,basket)")],
    )
    monitor.initialize([])
    assert monitor.update(0, [], ["inside(can,basket)"]).valid_prefix

    # A delayed duplicate observation first disappears and then reappears.
    assert monitor.update(1, ["inside(can,basket)"], []).valid_prefix
    report = monitor.update(2, [], ["inside(can,basket)"])
    assert report.valid_prefix
    assert monitor.finalize(["inside(can,basket)"]).conformant


def test_ambiguous_effect_branches_interpretations() -> None:
    shared_effect = "state(shared,changed)"
    monitor = EffectTriggeredHypothesisMonitor(
        [
            step(0, add=(shared_effect,), post=("state(first,done)",)),
            step(1, add=(shared_effect,), post=("state(second,done)",)),
        ],
        [],
        [],
    )
    monitor.initialize([])
    report = monitor.update(0, [], [shared_effect])
    assert report.valid_prefix
    assert report.hypothesis_count == 2


def test_blocked_future_effect_is_rejected() -> None:
    monitor = EffectTriggeredHypothesisMonitor(
        [
            step(0, add=("state(first,done)",), post=("state(first,done)",)),
            step(1, add=("state(second,done)",), post=("state(second,done)",)),
        ],
        [(0, 1)],
        [pred("state(second,done)")],
    )
    monitor.initialize([])
    report = monitor.update(0, [], ["state(second,done)"])
    assert not report.valid_prefix


if __name__ == "__main__":
    test_partial_effect_and_delayed_postcondition()
    test_repeated_completed_effect_is_a_noop()
    test_ambiguous_effect_branches_interpretations()
    test_blocked_future_effect_is_rejected()
    print("tolerant hypothesis monitor smoke checks passed")
