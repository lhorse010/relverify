from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from vla_runtime.plan_spec_monitor import (
    PlanStep,
    PlanViolation,
    _is_resource_predicate,
    _predicate_set,
)
from vla_runtime.task_monitor import Predicate


Event = tuple[str, Predicate]


@dataclass(frozen=True)
class PrefixHypothesis:
    completed_step_ids: frozenset[int] = frozenset()
    started_step_ids: frozenset[int] = frozenset()
    obligations: frozenset[Predicate] = frozenset()


@dataclass
class PrefixConsistencyReport:
    t: int
    valid_prefix: bool
    plan_done: bool
    hypothesis_count: int
    completed_step_ids: list[int] = field(default_factory=list)
    started_step_ids: list[int] = field(default_factory=list)
    obligations: list[str] = field(default_factory=list)
    observed_events: list[str] = field(default_factory=list)
    explained_events: list[str] = field(default_factory=list)
    violations: list[PlanViolation] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.plan_done

    @property
    def has_violation(self) -> bool:
        return bool(self.violations)

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "valid_prefix": self.valid_prefix,
            "plan_done": self.plan_done,
            "hypothesis_count": self.hypothesis_count,
            "completed_step_ids": self.completed_step_ids,
            "started_step_ids": self.started_step_ids,
            "obligations": self.obligations,
            "observed_events": self.observed_events,
            "explained_events": self.explained_events,
            "violations": [v.to_dict() for v in self.violations],
            "done": self.done,
        }


def _event_to_str(event: Event) -> str:
    sign, pred = event
    return f"{sign}{pred}"


def _step_effect_events(step: PlanStep) -> set[Event]:
    return (
        {("+", pred) for pred in step.effect_add if not _is_resource_predicate(pred)}
        | {("-", pred) for pred in step.effect_del if not _is_resource_predicate(pred)}
    )


def _holds(required: set[Predicate], state: set[Predicate]) -> bool:
    return all(pred in state for pred in required if not _is_resource_predicate(pred))


def _effects_hold(step: PlanStep, state: set[Predicate]) -> bool:
    for pred in step.effect_add:
        if not _is_resource_predicate(pred) and pred not in state:
            return False
    for pred in step.effect_del:
        if not _is_resource_predicate(pred) and pred in state:
            return False
    return True


def _missing(required: set[Predicate], state: set[Predicate]) -> list[Predicate]:
    return [
        pred
        for pred in sorted(required, key=str)
        if not _is_resource_predicate(pred) and pred not in state
    ]


class PlanSpecPrefixConsistencyMonitor:
    """Prefix-consistency verifier for predicate-grounded PlanSpecs.

    The monitor keeps a bounded set of hypotheses. A hypothesis represents one
    legal explanation of the observed scene-graph prefix. A transition is
    online-consistent if at least one hypothesis can explain the task-relevant
    predicate changes through dependency-satisfied PlanSpec steps.

    The two switches are intended for ablations:
      - check_preconditions=False: effects can explain a step even if the
        step's preconditions did not hold before the transition.
      - check_obligations=False: completed postconditions are not tracked as
        durable obligations.
    """

    def __init__(
        self,
        steps: list[PlanStep],
        dependencies: Iterable[tuple[int, int]] | None = None,
        *,
        check_preconditions: bool = True,
        check_obligations: bool = True,
        max_hypotheses: int = 256,
    ) -> None:
        if not steps:
            raise ValueError("PlanSpec must contain at least one step")
        self.steps = sorted(steps, key=lambda step: step.id)
        self.step_by_id = {step.id: step for step in self.steps}
        if len(self.step_by_id) != len(self.steps):
            raise ValueError("PlanSpec step ids must be unique")
        if dependencies is None:
            dependencies = [(self.steps[i].id, self.steps[i + 1].id) for i in range(len(self.steps) - 1)]
        self.dependencies = set(dependencies)
        self.predecessors = self._build_predecessors(self.dependencies)
        self._validate_dag()
        self.check_preconditions = check_preconditions
        self.check_obligations = check_obligations
        self.max_hypotheses = max_hypotheses
        self.effect_events_by_step = {
            step.id: _step_effect_events(step)
            for step in self.steps
        }
        self.plan_effect_events = set().union(*self.effect_events_by_step.values())
        self.reset()

    @classmethod
    def from_spec(
        cls,
        spec_path: str | Path,
        *,
        check_preconditions: bool = True,
        check_obligations: bool = True,
        max_hypotheses: int = 256,
    ) -> "PlanSpecPrefixConsistencyMonitor":
        data = json.loads(Path(spec_path).read_text())
        steps = [PlanStep.from_dict(item) for item in data["steps"]]
        dependencies = cls._dependencies_from_spec(data, steps)
        return cls(
            steps,
            dependencies=dependencies,
            check_preconditions=check_preconditions,
            check_obligations=check_obligations,
            max_hypotheses=max_hypotheses,
        )

    @staticmethod
    def _dependencies_from_spec(data: dict, steps: list[PlanStep]) -> list[tuple[int, int]] | None:
        if "dependencies" not in data and "edges" not in data:
            return None
        raw_edges = data.get("dependencies", data.get("edges", []))
        edges: list[tuple[int, int]] = []
        for edge in raw_edges:
            if isinstance(edge, dict):
                src = edge.get("from", edge.get("source", edge.get("src")))
                dst = edge.get("to", edge.get("target", edge.get("dst")))
            elif isinstance(edge, (list, tuple)) and len(edge) == 2:
                src, dst = edge
            else:
                raise ValueError(f"invalid dependency edge: {edge!r}")
            edges.append((int(src), int(dst)))
        return edges

    def _build_predecessors(self, dependencies: set[tuple[int, int]]) -> dict[int, set[int]]:
        predecessors = {step.id: set() for step in self.steps}
        for src, dst in dependencies:
            if src not in self.step_by_id:
                raise ValueError(f"dependency uses unknown source step id: {src}")
            if dst not in self.step_by_id:
                raise ValueError(f"dependency uses unknown target step id: {dst}")
            if src == dst:
                raise ValueError(f"dependency self-loop is not allowed: {src} -> {dst}")
            predecessors[dst].add(src)
        return predecessors

    def _validate_dag(self) -> None:
        indegree = {step.id: len(self.predecessors[step.id]) for step in self.steps}
        successors: dict[int, set[int]] = {step.id: set() for step in self.steps}
        for src, dst in self.dependencies:
            successors[src].add(dst)
        queue = sorted(step_id for step_id, degree in indegree.items() if degree == 0)
        seen: list[int] = []
        while queue:
            step_id = queue.pop(0)
            seen.append(step_id)
            for nxt in sorted(successors[step_id]):
                indegree[nxt] -= 1
                if indegree[nxt] == 0:
                    queue.append(nxt)
        if len(seen) != len(self.steps):
            raise ValueError("PlanSpec dependencies must form a DAG")

    def reset(self) -> None:
        self.hypotheses: set[PrefixHypothesis] = {PrefixHypothesis()}
        self.invalid = False

    def _available_steps(self, hyp: PrefixHypothesis) -> list[PlanStep]:
        return [
            step
            for step in self.steps
            if step.id not in hyp.completed_step_ids
            and self.predecessors[step.id] <= set(hyp.completed_step_ids)
        ]

    def _complete_ready_steps(
        self,
        hyp: PrefixHypothesis,
        state: set[Predicate],
    ) -> PrefixHypothesis:
        completed = set(hyp.completed_step_ids)
        started = set(hyp.started_step_ids)
        obligations = set(hyp.obligations)
        changed = True
        while changed:
            changed = False
            available = [
                step
                for step in self.steps
                if step.id not in completed
                and self.predecessors[step.id] <= completed
            ]
            for step in available:
                if not _holds(step.postcondition, state) or not _effects_hold(step, state):
                    continue
                completed.add(step.id)
                started.discard(step.id)
                if self.check_obligations:
                    obligations.update(
                        pred
                        for pred in step.postcondition
                        if not _is_resource_predicate(pred)
                    )
                changed = True
        return PrefixHypothesis(
            completed_step_ids=frozenset(completed),
            started_step_ids=frozenset(started),
            obligations=frozenset(obligations),
        )

    def _legal_steps_for_event(
        self,
        hyp: PrefixHypothesis,
        event: Event,
        previous: set[Predicate],
    ) -> list[PlanStep]:
        legal: list[PlanStep] = []
        for step in self._available_steps(hyp):
            if event not in self.effect_events_by_step[step.id]:
                continue
            if (
                self.check_preconditions
                and step.id not in hyp.started_step_ids
                and not _holds(step.precondition, previous)
            ):
                continue
            legal.append(step)
        return legal

    def _events(
        self,
        current: set[Predicate],
        previous: set[Predicate],
    ) -> list[Event]:
        added = current - previous
        removed = previous - current
        events = [
            ("+", pred)
            for pred in sorted(added, key=str)
            if not _is_resource_predicate(pred)
        ]
        events.extend(
            ("-", pred)
            for pred in sorted(removed, key=str)
            if not _is_resource_predicate(pred)
        )
        return events

    def _state_summary(self) -> tuple[list[int], list[int], list[str]]:
        if not self.hypotheses:
            return [], [], []
        completed = sorted(
            set.intersection(*(set(h.completed_step_ids) for h in self.hypotheses))
        )
        started = sorted(
            set.union(*(set(h.started_step_ids) for h in self.hypotheses))
        )
        obligations = sorted(
            {str(pred) for hyp in self.hypotheses for pred in hyp.obligations}
        )
        return completed, started, obligations

    def _all_done(self) -> bool:
        return any(len(hyp.completed_step_ids) == len(self.steps) for hyp in self.hypotheses)

    def step(
        self,
        t: int,
        current_sg: Iterable[str | Predicate | dict],
        previous_sg: Iterable[str | Predicate | dict] | None = None,
    ) -> PrefixConsistencyReport:
        current = _predicate_set(current_sg)
        previous = _predicate_set(previous_sg) if previous_sg is not None else set(current)
        observed_events = self._events(current, previous)
        plan_events = [event for event in observed_events if event in self.plan_effect_events]

        if self.invalid:
            return PrefixConsistencyReport(
                t=t,
                valid_prefix=False,
                plan_done=False,
                hypothesis_count=0,
                observed_events=[_event_to_str(event) for event in observed_events],
                violations=[
                    PlanViolation(
                        type="prefix_inconsistency",
                        description="no legal prefix hypothesis remains",
                    )
                ],
            )

        next_hypotheses: set[PrefixHypothesis] = set()
        violations: list[PlanViolation] = []
        explained_events: set[Event] = set()

        for raw_hyp in self.hypotheses:
            hyp = self._complete_ready_steps(raw_hyp, previous)
            choices: list[list[PlanStep | None]] = []
            local_violations: list[PlanViolation] = []

            for event in plan_events:
                legal_steps = self._legal_steps_for_event(hyp, event, previous)
                if not legal_steps:
                    local_violations.append(
                        PlanViolation(
                            type="prefix_inconsistency",
                            description="observed PlanSpec effect has no legal prefix explanation",
                            predicate=_event_to_str(event),
                        )
                    )
                    choices = []
                    break
                choices.append(list(legal_steps))

            if local_violations:
                violations.extend(local_violations)
                continue

            if not choices:
                candidate_hyps = [hyp]
            else:
                candidate_hyps = []
                for assignment in itertools.product(*choices):
                    selected_steps = {step.id: step for step in assignment}.values()
                    started = set(hyp.started_step_ids)
                    obligations = set(hyp.obligations)
                    for step in selected_steps:
                        started.add(step.id)
                        if self.check_obligations:
                            obligations.difference_update(step.effect_del)
                    candidate_hyps.append(
                        PrefixHypothesis(
                            completed_step_ids=hyp.completed_step_ids,
                            started_step_ids=frozenset(started),
                            obligations=frozenset(obligations),
                        )
                    )
                    for event in plan_events:
                        explained_events.add(event)

            for candidate in candidate_hyps:
                if self.check_obligations:
                    broken = [
                        pred
                        for pred in candidate.obligations
                        if pred not in current
                    ]
                    if broken:
                        for pred in sorted(broken, key=str):
                            violations.append(
                                PlanViolation(
                                    type="obligation_violation",
                                    description="durable postcondition was broken without a legal explaining step",
                                    predicate=str(pred),
                                )
                            )
                        continue
                next_hypotheses.add(self._complete_ready_steps(candidate, current))
                if len(next_hypotheses) >= self.max_hypotheses:
                    break
            if len(next_hypotheses) >= self.max_hypotheses:
                break

        self.hypotheses = next_hypotheses
        if not self.hypotheses:
            self.invalid = True
            if not violations:
                violations.append(
                    PlanViolation(
                        type="prefix_inconsistency",
                        description="no legal prefix hypothesis remains",
                    )
                )

        completed, started, obligations = self._state_summary()
        if self._all_done():
            completed = sorted(step.id for step in self.steps)
            started = []

        return PrefixConsistencyReport(
            t=t,
            valid_prefix=not self.invalid,
            plan_done=self._all_done(),
            hypothesis_count=len(self.hypotheses),
            completed_step_ids=completed,
            started_step_ids=started,
            obligations=obligations,
            observed_events=[_event_to_str(event) for event in observed_events],
            explained_events=[_event_to_str(event) for event in sorted(explained_events, key=_event_to_str)],
            violations=violations,
        )
