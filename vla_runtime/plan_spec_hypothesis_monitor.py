from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from vla_runtime.plan_spec_monitor import PlanStep, _predicate_set
from vla_runtime.task_monitor import Predicate, parse_predicate


Event = tuple[str, Predicate]


def _event_to_str(event: Event) -> str:
    sign, predicate = event
    return f"{sign}{predicate}"


def _step_effect_events(step: PlanStep) -> frozenset[Event]:
    return frozenset(
        {("+", predicate) for predicate in step.effect_add}
        | {("-", predicate) for predicate in step.effect_del}
    )


def _holds(required: Iterable[Predicate], state: set[Predicate]) -> bool:
    return set(required) <= state


def _terminal_goals(data: dict[str, Any], steps: list[PlanStep]) -> frozenset[Predicate]:
    raw_goals = (
        data.get("terminal_goal")
        or data.get("terminal_goals")
        or data.get("goals")
    )
    if raw_goals:
        return frozenset(parse_predicate(str(raw)) for raw in raw_goals)

    goals: set[Predicate] = set()
    for step in steps:
        for predicate in step.postcondition:
            if predicate.kind == "grasped":
                continue
            if predicate.kind == "state" and predicate.args[:1] == ("gripper",):
                continue
            goals.add(predicate)
    return frozenset(goals)


@dataclass(frozen=True)
class ProgressHypothesis:
    """One feasible interpretation of task progress.

    Active steps are represented by their matched signed effects. Keeping this
    mapping inside each immutable hypothesis lets ambiguous event assignments
    branch without merging mutually exclusive explanations.
    """

    completed_step_ids: frozenset[int] = frozenset()
    matched_effects_by_step: tuple[tuple[int, frozenset[Event]], ...] = ()

    @property
    def active_step_ids(self) -> frozenset[int]:
        return frozenset(step_id for step_id, _events in self.matched_effects_by_step)

    def matched_effects(self) -> dict[int, set[Event]]:
        return {
            step_id: set(events)
            for step_id, events in self.matched_effects_by_step
        }

    @classmethod
    def create(
        cls,
        completed_step_ids: Iterable[int],
        matched_effects: dict[int, set[Event]],
    ) -> "ProgressHypothesis":
        return cls(
            completed_step_ids=frozenset(completed_step_ids),
            matched_effects_by_step=tuple(
                (step_id, frozenset(events))
                for step_id, events in sorted(matched_effects.items())
            ),
        )


@dataclass(frozen=True)
class RejectedExplanation:
    completed_step_ids: tuple[int, ...]
    active_step_ids: tuple[int, ...]
    matched_effects_by_step: tuple[tuple[int, tuple[str, ...]], ...]
    unaccepted_events: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "completed_step_ids": list(self.completed_step_ids),
            "active_step_ids": list(self.active_step_ids),
            "matched_effects_by_step": {
                str(step_id): list(events)
                for step_id, events in self.matched_effects_by_step
            },
            "unaccepted_events": list(self.unaccepted_events),
        }


@dataclass
class HypothesisMonitorReport:
    t: int
    valid_prefix: bool
    hypothesis_count: int
    observed_effect_events: list[str] = field(default_factory=list)
    definitely_completed_step_ids: list[int] = field(default_factory=list)
    possibly_completed_step_ids: list[int] = field(default_factory=list)
    possibly_active_step_ids: list[int] = field(default_factory=list)
    rejected_event: str | None = None
    rejected_explanations: list[RejectedExplanation] = field(default_factory=list)

    @property
    def has_violation(self) -> bool:
        return not self.valid_prefix

    def to_dict(self) -> dict[str, Any]:
        return {
            "t": self.t,
            "valid_prefix": self.valid_prefix,
            "hypothesis_count": self.hypothesis_count,
            "observed_effect_events": self.observed_effect_events,
            "definitely_completed_step_ids": self.definitely_completed_step_ids,
            "possibly_completed_step_ids": self.possibly_completed_step_ids,
            "possibly_active_step_ids": self.possibly_active_step_ids,
            "rejected_event": self.rejected_event,
            "rejected_explanations": [
                item.to_dict() for item in self.rejected_explanations
            ],
        }


@dataclass
class TerminalConformanceReport:
    conformant: bool
    hypothesis_count: int
    accepting_hypothesis_count: int
    definitely_completed_step_ids: list[int]
    possibly_completed_step_ids: list[int]
    terminal_goals: list[str]
    missing_terminal_predicates: list[str]
    candidate_evidence: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "conformant": self.conformant,
            "hypothesis_count": self.hypothesis_count,
            "accepting_hypothesis_count": self.accepting_hypothesis_count,
            "definitely_completed_step_ids": self.definitely_completed_step_ids,
            "possibly_completed_step_ids": self.possibly_completed_step_ids,
            "terminal_goals": self.terminal_goals,
            "missing_terminal_predicates": self.missing_terminal_predicates,
            "candidate_evidence": self.candidate_evidence,
        }


class EffectTriggeredHypothesisMonitor:
    """Execution--specification consistency verifier.

    Initialization activates dependency-free steps whose preconditions hold.
    Each predicate-state transition is handled as one event batch. A relevant
    event can provide new evidence for an active step or be absorbed as a
    no-op when an active or completed step already explains it. Ambiguous
    assignments produce separate interpretations. A step completes after at
    least one effect has been matched and its postconditions hold. Newly
    enabled steps are activated after the complete event batch has been
    accepted and completion has been updated.
    """

    def __init__(
        self,
        steps: list[PlanStep],
        dependencies: Iterable[tuple[int, int]],
        terminal_goals: Iterable[Predicate],
        *,
        max_hypotheses: int = 10_000,
    ) -> None:
        if not steps:
            raise ValueError("task specification must contain at least one step")
        self.steps = sorted(steps, key=lambda step: step.id)
        self.step_by_id = {step.id: step for step in self.steps}
        if len(self.step_by_id) != len(self.steps):
            raise ValueError("task specification step ids must be unique")
        self.dependencies = set(dependencies)
        self.predecessors = self._build_predecessors()
        self._validate_dag()
        self.terminal_goals = frozenset(terminal_goals)
        self.effect_events_by_step = {
            step.id: _step_effect_events(step) for step in self.steps
        }
        self.plan_effect_events = frozenset().union(*self.effect_events_by_step.values())
        self.max_hypotheses = max_hypotheses
        self.reset()

    @classmethod
    def from_spec(
        cls,
        spec_path: str | Path,
        *,
        max_hypotheses: int = 10_000,
    ) -> "EffectTriggeredHypothesisMonitor":
        data = json.loads(Path(spec_path).read_text(encoding="utf-8"))
        steps = [PlanStep.from_dict(item) for item in data["steps"]]
        raw_edges = data.get("dependencies", data.get("edges"))
        if raw_edges is None:
            dependencies = [
                (steps[index].id, steps[index + 1].id)
                for index in range(len(steps) - 1)
            ]
        else:
            dependencies = []
            for edge in raw_edges:
                if isinstance(edge, dict):
                    source = edge.get("from", edge.get("source", edge.get("src")))
                    target = edge.get("to", edge.get("target", edge.get("dst")))
                elif isinstance(edge, (list, tuple)) and len(edge) == 2:
                    source, target = edge
                else:
                    raise ValueError(f"invalid dependency edge: {edge!r}")
                dependencies.append((int(source), int(target)))
        return cls(
            steps,
            dependencies,
            _terminal_goals(data, steps),
            max_hypotheses=max_hypotheses,
        )

    def _build_predecessors(self) -> dict[int, frozenset[int]]:
        predecessors: dict[int, set[int]] = {
            step.id: set() for step in self.steps
        }
        for source, target in self.dependencies:
            if source not in self.step_by_id or target not in self.step_by_id:
                raise ValueError(f"dependency references unknown step: {source} -> {target}")
            if source == target:
                raise ValueError(f"dependency self-loop is not allowed: {source} -> {target}")
            predecessors[target].add(source)
        return {
            step_id: frozenset(values)
            for step_id, values in predecessors.items()
        }

    def _validate_dag(self) -> None:
        indegree = {
            step_id: len(predecessors)
            for step_id, predecessors in self.predecessors.items()
        }
        successors = {step.id: set() for step in self.steps}
        for source, target in self.dependencies:
            successors[source].add(target)
        frontier = sorted(step_id for step_id, degree in indegree.items() if degree == 0)
        visited = 0
        while frontier:
            step_id = frontier.pop(0)
            visited += 1
            for target in sorted(successors[step_id]):
                indegree[target] -= 1
                if indegree[target] == 0:
                    frontier.append(target)
        if visited != len(self.steps):
            raise ValueError("PlanSpec dependencies must form a DAG")

    def reset(self) -> None:
        self.hypotheses: set[ProgressHypothesis] = set()
        self.invalid = False
        self.initially_eligible_step_ids_cache: list[int] = []

    def initially_eligible_step_ids(
        self,
        initial_scene_graph: Iterable[str | Predicate | dict],
    ) -> list[int]:
        initial_state = _predicate_set(initial_scene_graph)
        return [
            step.id
            for step in self.steps
            if not self.predecessors[step.id]
            and _holds(step.precondition, initial_state)
        ]

    def initialize(
        self,
        initial_scene_graph: Iterable[str | Predicate | dict],
    ) -> list[int]:
        self.reset()
        self.initially_eligible_step_ids_cache = self.initially_eligible_step_ids(
            initial_scene_graph
        )
        active = {
            step_id: set()
            for step_id in self.initially_eligible_step_ids_cache
        }
        self.hypotheses = {ProgressHypothesis.create(set(), active)}
        return list(self.initially_eligible_step_ids_cache)

    def _events(
        self,
        current: set[Predicate],
        previous: set[Predicate],
    ) -> list[Event]:
        events = [("+", predicate) for predicate in current - previous]
        events.extend(("-", predicate) for predicate in previous - current)
        return sorted(events, key=_event_to_str)

    def _accept_event_batch(
        self,
        hypothesis: ProgressHypothesis,
        events: list[Event],
    ) -> tuple[set[ProgressHypothesis], RejectedExplanation | None]:
        assignments: set[ProgressHypothesis] = {hypothesis}
        for event in events:
            next_assignments: set[ProgressHypothesis] = set()
            for candidate in assignments:
                matched = candidate.matched_effects()
                explained_by_progress = any(
                    event in self.effect_events_by_step[step_id]
                    for step_id in candidate.completed_step_ids
                ) or any(
                    event in step_events
                    for step_events in matched.values()
                )
                if explained_by_progress:
                    next_assignments.add(candidate)
                for step_id in sorted(candidate.active_step_ids):
                    if event not in self.effect_events_by_step[step_id]:
                        continue
                    if event in matched[step_id]:
                        continue
                    updated = {
                        active_id: set(active_events)
                        for active_id, active_events in matched.items()
                    }
                    updated[step_id].add(event)
                    next_assignments.add(
                        ProgressHypothesis.create(
                            candidate.completed_step_ids,
                            updated,
                        )
                    )
            assignments = next_assignments
            if not assignments:
                matched = hypothesis.matched_effects()
                return set(), RejectedExplanation(
                    completed_step_ids=tuple(sorted(hypothesis.completed_step_ids)),
                    active_step_ids=tuple(sorted(hypothesis.active_step_ids)),
                    matched_effects_by_step=tuple(
                        (
                            step_id,
                            tuple(sorted(_event_to_str(item) for item in step_events)),
                        )
                        for step_id, step_events in sorted(matched.items())
                    ),
                    unaccepted_events=(_event_to_str(event),),
                )
        return assignments, None

    def _complete_and_activate(
        self,
        hypothesis: ProgressHypothesis,
        state: set[Predicate],
    ) -> ProgressHypothesis:
        completed = set(hypothesis.completed_step_ids)
        active = hypothesis.matched_effects()
        newly_completed = {
            step_id
            for step_id, matched_events in active.items()
            if matched_events
            and _holds(self.step_by_id[step_id].postcondition, state)
        }
        completed.update(newly_completed)
        for step_id in newly_completed:
            active.pop(step_id)

        for step in self.steps:
            if step.id in completed or step.id in active:
                continue
            if not self.predecessors[step.id] <= completed:
                continue
            if not _holds(step.precondition, state):
                continue
            active[step.id] = set()
        return ProgressHypothesis.create(completed, active)

    def _state_summary(self) -> tuple[list[int], list[int], list[int]]:
        if not self.hypotheses:
            return [], [], []
        completed_sets = [set(item.completed_step_ids) for item in self.hypotheses]
        definitely_completed = sorted(set.intersection(*completed_sets))
        possibly_completed = sorted(set.union(*completed_sets))
        possibly_active = sorted(
            set().union(*(item.active_step_ids for item in self.hypotheses))
        )
        return definitely_completed, possibly_completed, possibly_active

    def update(
        self,
        t: int,
        previous_scene_graph: Iterable[str | Predicate | dict],
        current_scene_graph: Iterable[str | Predicate | dict],
    ) -> HypothesisMonitorReport:
        previous_state = _predicate_set(previous_scene_graph)
        current_state = _predicate_set(current_scene_graph)
        relevant_events = [
            event
            for event in self._events(current_state, previous_state)
            if event in self.plan_effect_events
        ]
        if self.invalid:
            return HypothesisMonitorReport(
                t=t,
                valid_prefix=False,
                hypothesis_count=0,
                observed_effect_events=[
                    _event_to_str(event) for event in relevant_events
                ],
            )

        successors: set[ProgressHypothesis] = set()
        rejected: list[RejectedExplanation] = []
        for hypothesis in self.hypotheses:
            accepted, rejection = self._accept_event_batch(
                hypothesis,
                relevant_events,
            )
            if rejection is not None:
                rejected.append(rejection)
            for candidate in accepted:
                successors.add(self._complete_and_activate(candidate, current_state))

        if not successors:
            self.hypotheses = set()
            self.invalid = True
            rejected_event = None
            if rejected and rejected[0].unaccepted_events:
                rejected_event = rejected[0].unaccepted_events[0]
            return HypothesisMonitorReport(
                t=t,
                valid_prefix=False,
                hypothesis_count=0,
                observed_effect_events=[
                    _event_to_str(event) for event in relevant_events
                ],
                rejected_event=rejected_event,
                rejected_explanations=rejected,
            )
        if len(successors) > self.max_hypotheses:
            raise RuntimeError(
                "interpretation limit exceeded: "
                f"{len(successors)} > {self.max_hypotheses}"
            )
        self.hypotheses = successors
        definitely_completed, possibly_completed, possibly_active = self._state_summary()
        return HypothesisMonitorReport(
            t=t,
            valid_prefix=True,
            hypothesis_count=len(self.hypotheses),
            observed_effect_events=[
                _event_to_str(event) for event in relevant_events
            ],
            definitely_completed_step_ids=definitely_completed,
            possibly_completed_step_ids=possibly_completed,
            possibly_active_step_ids=possibly_active,
        )

    def step(
        self,
        t: int,
        current_scene_graph: Iterable[str | Predicate | dict],
        previous_scene_graph: Iterable[str | Predicate | dict],
    ) -> HypothesisMonitorReport:
        return self.update(t, previous_scene_graph, current_scene_graph)

    def has_task_completion(
        self,
        final_scene_graph: Iterable[str | Predicate | dict],
    ) -> bool:
        return self.finalize(final_scene_graph).conformant

    def finalize(
        self,
        final_scene_graph: Iterable[str | Predicate | dict],
    ) -> TerminalConformanceReport:
        final_state = _predicate_set(final_scene_graph)
        all_step_ids = frozenset(self.step_by_id)
        accepting = [
            hypothesis
            for hypothesis in self.hypotheses
            if hypothesis.completed_step_ids == all_step_ids
            and _holds(self.terminal_goals, final_state)
        ]
        definitely_completed, possibly_completed, _possibly_active = self._state_summary()
        missing_terminal = sorted(self.terminal_goals - final_state, key=str)
        candidate_evidence = []
        for hypothesis in sorted(
            self.hypotheses,
            key=lambda item: (
                sorted(item.completed_step_ids),
                sorted(item.active_step_ids),
            ),
        ):
            matched = hypothesis.matched_effects()
            candidate_evidence.append(
                {
                    "completed_step_ids": sorted(hypothesis.completed_step_ids),
                    "active_step_ids": sorted(hypothesis.active_step_ids),
                    "matched_effects_by_step": {
                        str(step_id): sorted(
                            _event_to_str(event) for event in events
                        )
                        for step_id, events in sorted(matched.items())
                    },
                    "incomplete_step_ids": sorted(
                        all_step_ids - hypothesis.completed_step_ids
                    ),
                    "missing_terminal_predicates": [
                        str(predicate) for predicate in missing_terminal
                    ],
                }
            )
        return TerminalConformanceReport(
            conformant=bool(accepting),
            hypothesis_count=len(self.hypotheses),
            accepting_hypothesis_count=len(accepting),
            definitely_completed_step_ids=definitely_completed,
            possibly_completed_step_ids=possibly_completed,
            terminal_goals=[
                str(predicate) for predicate in sorted(self.terminal_goals, key=str)
            ],
            missing_terminal_predicates=[
                str(predicate) for predicate in missing_terminal
            ],
            candidate_evidence=candidate_evidence,
        )
