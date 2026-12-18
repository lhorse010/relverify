from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from vla_runtime.task_monitor import Predicate, parse_predicate, relation_to_predicate


def _parse_signed_predicate(s: str) -> tuple[str, Predicate]:
    raw = s.strip()
    if not raw or raw[0] not in "+-":
        raise ValueError(f"effect predicate must start with + or -: {s!r}")
    return raw[0], parse_predicate(raw[1:].strip())


def _predicate_set(items: Iterable[str | Predicate | dict]) -> set[Predicate]:
    out: set[Predicate] = set()
    for item in items:
        if isinstance(item, Predicate):
            out.add(item)
        elif isinstance(item, str):
            out.add(parse_predicate(item))
        elif isinstance(item, dict):
            pred = relation_to_predicate(item)
            if pred is not None:
                out.add(pred)
        else:
            raise TypeError(f"unsupported scene graph item: {type(item)!r}")
    return out


def _is_resource_predicate(pred: Predicate) -> bool:
    return pred.kind == "state" and pred.args[:1] == ("gripper",)


@dataclass
class PlanStep:
    id: int
    name: str
    skill: str
    arguments: list[str]
    precondition: set[Predicate]
    effect_add: set[Predicate]
    effect_del: set[Predicate]
    postcondition: set[Predicate]

    @classmethod
    def from_dict(cls, data: dict) -> "PlanStep":
        add: set[Predicate] = set()
        delete: set[Predicate] = set()
        for raw in data.get("effect", []):
            sign, pred = _parse_signed_predicate(raw)
            if sign == "+":
                add.add(pred)
            else:
                delete.add(pred)
        return cls(
            id=int(data["id"]),
            name=str(data["name"]),
            skill=str(data.get("skill", "")),
            arguments=list(data.get("arguments", [])),
            precondition={parse_predicate(x) for x in data.get("precondition", [])},
            effect_add=add,
            effect_del=delete,
            postcondition={parse_predicate(x) for x in data.get("postcondition", [])},
        )


@dataclass
class PlanViolation:
    type: str
    description: str
    step_id: int | None = None
    step_name: str | None = None
    predicate: str | None = None

    def to_dict(self) -> dict:
        return {
            "type": self.type,
            "description": self.description,
            "step_id": self.step_id,
            "step_name": self.step_name,
            "predicate": self.predicate,
        }


@dataclass
class PlanMonitorReport:
    t: int
    current_step_id: int | None
    current_step_name: str | None
    completed_step_ids: list[int] = field(default_factory=list)
    observed_effects: list[str] = field(default_factory=list)
    violations: list[PlanViolation] = field(default_factory=list)
    step_started: bool = False
    pending_frames: int | None = None
    pending_postconditions: list[str] = field(default_factory=list)
    available_step_ids: list[int] = field(default_factory=list)
    active_step_ids: list[int] = field(default_factory=list)
    all_completed_step_ids: list[int] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.current_step_id is None

    @property
    def has_violation(self) -> bool:
        return bool(self.violations)

    def to_dict(self) -> dict:
        return {
            "t": self.t,
            "current_step_id": self.current_step_id,
            "current_step_name": self.current_step_name,
            "completed_step_ids": self.completed_step_ids,
            "observed_effects": self.observed_effects,
            "violations": [v.to_dict() for v in self.violations],
            "done": self.done,
            "step_started": self.step_started,
            "pending_frames": self.pending_frames,
            "pending_postconditions": self.pending_postconditions,
            "available_step_ids": self.available_step_ids,
            "active_step_ids": self.active_step_ids,
            "all_completed_step_ids": self.all_completed_step_ids,
        }


class PlanSpecMonitor:
    """Runtime verifier for a predicate-grounded PlanSpec.

    The monitor supports both the older linear PlanSpec schema and the newer
    task-plan DAG schema. For a DAG, it tracks completed nodes and treats all
    dependency-satisfied unfinished nodes as the current frontier.

    This is a minimal online conformance checker. It only checks:
      1. preconditions when a frontier step is first triggered by an effect;
      2. dependency-order violations.

    Alignment rule:
      - if an event can be explained by any available frontier step, align it
        there;
      - once a step has started, later effects for that same step do not
        re-check the precondition because the precondition may naturally stop
        holding during execution;
      - if several frontier steps could explain the same event, keep the
        existential interpretation and do not report a violation if at least
        one explanation satisfies its precondition;
      - if an event can only be explained by unfinished steps whose dependencies
        are not complete, report a dependency-order violation.

    All other events are ignored.
    """

    def __init__(
        self,
        steps: list[PlanStep],
        dependencies: Iterable[tuple[int, int]] | None = None,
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
        self.effect_event_counts = self._build_effect_event_counts(steps)
        self.reset()

    @classmethod
    def from_spec(cls, spec_path: str | Path) -> "PlanSpecMonitor":
        data = json.loads(Path(spec_path).read_text())
        steps = [PlanStep.from_dict(item) for item in data["steps"]]
        dependencies = cls._dependencies_from_spec(data, steps)
        return cls(steps, dependencies=dependencies)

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
        self.completed_step_ids: set[int] = set()
        self.started_step_ids: set[int] = set()
        self.pending_since_by_step: dict[int, int] = {}
        self.seen_effect_add_by_step: dict[int, set[Predicate]] = {
            step.id: set() for step in self.steps
        }
        self.seen_effect_del_by_step: dict[int, set[Predicate]] = {
            step.id: set() for step in self.steps
        }

    def _current_step(self) -> PlanStep | None:
        available = self._available_steps()
        if not available:
            return None
        return available[0]

    def _available_steps(self) -> list[PlanStep]:
        return [
            step
            for step in self.steps
            if step.id not in self.completed_step_ids
            and self.predecessors[step.id] <= self.completed_step_ids
        ]

    def _blocked_steps(self) -> list[PlanStep]:
        return [
            step
            for step in self.steps
            if step.id not in self.completed_step_ids
            and not (self.predecessors[step.id] <= self.completed_step_ids)
        ]

    @staticmethod
    def _holds(required: set[Predicate], state: set[Predicate]) -> bool:
        return all(pred in state for pred in required if not _is_resource_predicate(pred))

    @staticmethod
    def _missing(required: set[Predicate], state: set[Predicate]) -> list[Predicate]:
        return [
            pred
            for pred in sorted(required, key=str)
            if not _is_resource_predicate(pred) and pred not in state
        ]

    def _step_done(self, step: PlanStep, state: set[Predicate]) -> bool:
        return self._holds(step.postcondition, state)

    def _observed_effects(
        self,
        step: PlanStep,
        added: set[Predicate],
        removed: set[Predicate],
    ) -> list[str]:
        observed: list[str] = []
        for pred in sorted(step.effect_add & added, key=str):
            if _is_resource_predicate(pred):
                continue
            self.seen_effect_add_by_step[step.id].add(pred)
            observed.append(f"+{pred}")
        for pred in sorted(step.effect_del & removed, key=str):
            if _is_resource_predicate(pred):
                continue
            self.seen_effect_del_by_step[step.id].add(pred)
            observed.append(f"-{pred}")
        return observed

    @staticmethod
    def _step_effect_events(step: PlanStep) -> set[str]:
        return (
            {f"+{pred}" for pred in step.effect_add if not _is_resource_predicate(pred)}
            | {f"-{pred}" for pred in step.effect_del if not _is_resource_predicate(pred)}
        )

    @classmethod
    def _build_effect_event_counts(cls, steps: list[PlanStep]) -> dict[str, int]:
        counts: dict[str, int] = {}
        for step in steps:
            for event in cls._step_effect_events(step):
                counts[event] = counts.get(event, 0) + 1
        return counts

    def _unambiguous_events(self, events: list[str]) -> list[str]:
        return [event for event in events if self.effect_event_counts.get(event, 0) == 1]

    @staticmethod
    def _effect_events(
        step: PlanStep,
        added: set[Predicate],
        removed: set[Predicate],
    ) -> list[str]:
        observed: list[str] = []
        for pred in sorted(step.effect_add & added, key=str):
            if _is_resource_predicate(pred):
                continue
            observed.append(f"+{pred}")
        for pred in sorted(step.effect_del & removed, key=str):
            if _is_resource_predicate(pred):
                continue
            observed.append(f"-{pred}")
        return observed

    def _mark_started(self, step_id: int, t: int) -> None:
        if step_id not in self.started_step_ids:
            self.started_step_ids.add(step_id)
            self.pending_since_by_step[step_id] = t

    def _pending_postconditions(
        self,
        steps: list[PlanStep],
        state: set[Predicate],
    ) -> list[str]:
        pending: list[str] = []
        for step in steps:
            if step.id not in self.started_step_ids:
                continue
            for pred in self._missing(step.postcondition, state):
                pending.append(f"step{step.id}:{pred}")
        return pending

    def _complete_ready_steps(self, state: set[Predicate]) -> list[int]:
        completed: list[int] = []
        changed = True
        while changed:
            changed = False
            for step in self._available_steps():
                if step.id in self.completed_step_ids:
                    continue
                if not self._step_done(step, state):
                    continue
                self.completed_step_ids.add(step.id)
                self.started_step_ids.discard(step.id)
                self.pending_since_by_step.pop(step.id, None)
                completed.append(step.id)
                changed = True
        return completed

    def _matching_steps(
        self,
        steps: list[PlanStep],
        added: set[Predicate],
        removed: set[Predicate],
    ) -> list[tuple[PlanStep, list[str]]]:
        out: list[tuple[PlanStep, list[str]]] = []
        for step in steps:
            events = self._effect_events(step, added, removed)
            if events:
                out.append((step, events))
        return out

    def step(
        self,
        t: int,
        current_sg: Iterable[str | Predicate | dict],
        previous_sg: Iterable[str | Predicate | dict] | None = None,
    ) -> PlanMonitorReport:
        current = _predicate_set(current_sg)
        previous = _predicate_set(previous_sg) if previous_sg is not None else set(current)
        added = current - previous
        removed = previous - current

        self._complete_ready_steps(previous)
        if len(self.completed_step_ids) == len(self.steps):
            return PlanMonitorReport(
                t=t,
                current_step_id=None,
                current_step_name=None,
                all_completed_step_ids=sorted(self.completed_step_ids),
            )

        violations: list[PlanViolation] = []
        observed: list[str] = []
        available = self._available_steps()
        available_matches = self._matching_steps(available, added, removed)

        if available_matches:
            started_matches = [
                (step, events)
                for step, events in available_matches
                if step.id in self.started_step_ids
            ]
            for step, events in started_matches:
                self._mark_started(step.id, t)
                observed.extend(f"step{step.id}:{event}" for event in events)
                self._observed_effects(step, added, removed)

            explained_by_started = {
                event
                for _step, events in started_matches
                for event in events
            }
            new_matches = []
            for step, events in available_matches:
                if step.id in self.started_step_ids:
                    continue
                unexplained_events = [
                    event for event in events if event not in explained_by_started
                ]
                if unexplained_events:
                    new_matches.append((step, unexplained_events))

            precondition_ok = [
                (step, events)
                for step, events in new_matches
                if self._holds(step.precondition, previous)
            ]
            aligned_new = precondition_ok or new_matches
            for step, events in aligned_new:
                self._mark_started(step.id, t)
                observed.extend(f"step{step.id}:{event}" for event in events)
                self._observed_effects(step, added, removed)
            if new_matches and not precondition_ok:
                step, _events = aligned_new[0]
                for pred in self._missing(step.precondition, previous):
                    violations.append(
                        PlanViolation(
                            type="precondition_violation",
                            description="frontier step started while precondition was not satisfied",
                            step_id=step.id,
                            step_name=step.name,
                            predicate=str(pred),
                        )
                    )
        else:
            blocked_matches = self._matching_steps(self._blocked_steps(), added, removed)
            for step, events in blocked_matches:
                missing_deps = sorted(self.predecessors[step.id] - self.completed_step_ids)
                for event in self._unambiguous_events(events):
                    violations.append(
                        PlanViolation(
                            type="dependency_order_violation",
                            description=(
                                f"step '{step.name}' effect observed before dependency "
                                f"steps {missing_deps} completed"
                            ),
                            step_id=step.id,
                            step_name=step.name,
                            predicate=event,
                        )
                    )

        completed_ids = self._complete_ready_steps(current)
        current_step = self._current_step()
        available = self._available_steps()
        pending_frames = None
        active_step_ids = sorted(self.started_step_ids)
        if active_step_ids:
            pending_frames = max(t - self.pending_since_by_step.get(step_id, t) for step_id in active_step_ids)
        pending_postconditions = self._pending_postconditions(available, current)
        return PlanMonitorReport(
            t=t,
            current_step_id=current_step.id if current_step else None,
            current_step_name=current_step.name if current_step else None,
            completed_step_ids=completed_ids,
            observed_effects=observed,
            violations=violations,
            step_started=bool(active_step_ids),
            pending_frames=pending_frames,
            pending_postconditions=pending_postconditions,
            available_step_ids=[step.id for step in available],
            active_step_ids=active_step_ids,
            all_completed_step_ids=sorted(self.completed_step_ids),
        )
