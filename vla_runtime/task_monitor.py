"""Shared predicate types and a legacy phase-based task monitor.

The monitor consumes a phase specification and scene-graph relation stream,
classifies the current phase with weighted feature matching, and reports broken
phase constraints or contact with task-irrelevant objects. RelVerify uses the
predicate parsing utilities from this module but performs progress verification
with the interpretation-set monitor.

Usage:
    from vla_runtime.task_monitor import TaskMonitor
    monitor = TaskMonitor.from_spec("task_specs/libero_10_task0.json")
    monitor.reset()
    for step_idx, sg in enumerate(episode):
        report = monitor.step(step_idx, sg)
        for v in report.violations:
            print(v)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable


# ---------- predicate parsing ----------

_PRED_RE = re.compile(r"^\s*([a-zA-Z_][\w]*)\s*\((.*)\)\s*$")


@dataclass(frozen=True)
class Predicate:
    """A grounded predicate parsed from strings such as:
        grasped(gripper, soup)    → kind="grasped"  args=("gripper","soup")
        on(soup, table)           → kind="on"       args=("soup","table")
        inside(soup, basket)      → kind="inside"   args=("soup","basket")
        state(gripper, open)      → kind="state"    args=("gripper","open")
        contact(gripper, X)       → kind="contact"  args=("gripper","X")
        near(a, b)                → kind="near"     args=("a","b")
        right_of(a, b)            → kind="right_of" args=("a","b")
    """
    kind: str
    args: tuple

    def __str__(self) -> str:
        return f"{self.kind}({', '.join(self.args)})"


def parse_predicate(s: str) -> Predicate:
    m = _PRED_RE.match(s)
    if not m:
        raise ValueError(f"invalid predicate string: {s!r}")
    kind = m.group(1)
    args = tuple(x.strip() for x in m.group(2).split(","))
    return Predicate(kind=kind, args=args)


def relation_to_predicate(r: dict) -> Predicate | None:
    """Convert a scene-graph relation dictionary to a predicate."""
    t = r.get("relation_type")
    if t == "state":
        return Predicate("state", (r["subject_label"], r["object_value"]))
    if t in (
        "grasped",
        "on",
        "inside",
        "contact",
        "left_of",
        "right_of",
        "front_of",
        "back_of",
        "above",
        "below",
        "placed_right_of",
    ):
        return Predicate(t, (r["subject_label"], r["object_label"]))
    if t == "near":
        a, b = r.get("object_label_1"), r.get("object_label_2")
        if a and b:
            return Predicate("near", tuple(sorted((a, b))))
    return None


def sg_as_predicate_set(sg: list[dict]) -> set[Predicate]:
    out = set()
    for r in sg:
        p = relation_to_predicate(r)
        if p is not None:
            out.add(p)
    return out


# ---------- data classes ----------

@dataclass
class Phase:
    id: int
    name: str
    features: list[Predicate]
    must_hold: list[Predicate]

    @classmethod
    def from_dict(cls, d: dict) -> "Phase":
        return cls(
            id=int(d["id"]),
            name=str(d["name"]),
            features=[parse_predicate(x) for x in d.get("features", [])],
            must_hold=[parse_predicate(x) for x in d.get("must_hold", [])],
        )


@dataclass
class Violation:
    type: str                 # "must_hold_broken" | "contact_irrelevant"
    description: str
    predicate: str | None = None
    phase_id: int | None = None
    phase_name: str | None = None
    consecutive_frames: int = 1

    def __str__(self) -> str:
        head = f"[{self.type}] {self.description}"
        if self.phase_name:
            head += f"  (phase={self.phase_name})"
        if self.consecutive_frames > 1:
            head += f"  ({self.consecutive_frames} consecutive frames)"
        return head


@dataclass
class MonitorReport:
    step_idx: int
    phase_id: int
    phase_name: str
    phase_score: float
    violations: list[Violation] = field(default_factory=list)

    @property
    def has_violation(self) -> bool:
        return bool(self.violations)


# ---------- the monitor ----------

DEFAULT_FEATURE_WEIGHTS: dict[str, float] = {
    "state(gripper,open)": 2.0,
    "state(gripper,closed)": 2.0,
}


class TaskMonitor:
    def __init__(
        self,
        phases: list[Phase],
        task_relevant_objects: set[str],
        tolerance_frames: int = 5,
        feature_weights: dict[str, float] | None = None,
    ) -> None:
        if not phases:
            raise ValueError("task spec must have at least one phase")
        self.phases = phases
        self.task_relevant_objects = set(task_relevant_objects)
        self.tolerance_frames = int(tolerance_frames)
        self.feature_weights = {**DEFAULT_FEATURE_WEIGHTS, **(feature_weights or {})}
        self._broken_streak: dict[tuple[int, str], int] = {}
        self._last_phase_id: int | None = None

    @classmethod
    def from_spec(cls, spec_path: str | Path) -> "TaskMonitor":
        data = json.loads(Path(spec_path).read_text())
        phases = [Phase.from_dict(d) for d in data["phases"]]
        relevant = set(data.get("task_relevant_objects") or data.get("focus_objects") or [])
        tol = int(data.get("tolerance_frames", 5))
        fw_raw = data.get("feature_weights") or {}
        fw = {cls._normalize_weight_key(k): float(v) for k, v in fw_raw.items()}
        return cls(
            phases=phases,
            task_relevant_objects=relevant,
            tolerance_frames=tol,
            feature_weights=fw,
        )

    @staticmethod
    def _normalize_weight_key(s: str) -> str:
        return s.replace(" ", "")

    def _pred_weight(self, pred: Predicate) -> float:
        key = str(pred).replace(" ", "")
        return self.feature_weights.get(key, 1.0)

    def reset(self) -> None:
        self._broken_streak.clear()
        self._last_phase_id = None

    # ------- phase classification -------

    def _classify_phase(self, sg_preds: set[Predicate]) -> tuple[Phase, float]:
        """Classify the current phase using weighted feature coverage.

        score(phase) = sum(w(f) for f in features if f in sg) / sum(w(f) for f in features)

        Ties first preserve the previous phase, then prefer the candidate with
        more must-hold constraints.
        """
        scored: list[tuple[Phase, float]] = []
        for ph in self.phases:
            if not ph.features:
                continue
            total_w = sum(self._pred_weight(f) for f in ph.features)
            if total_w == 0:
                continue
            matched_w = sum(self._pred_weight(f) for f in ph.features if f in sg_preds)
            scored.append((ph, matched_w / total_w))

        if not scored:
            return self.phases[0], 0.0

        best_score = max(s for _, s in scored)
        candidates = [ph for ph, s in scored if s == best_score]
        if len(candidates) == 1:
            return candidates[0], best_score
        if self._last_phase_id is not None:
            for ph in candidates:
                if ph.id == self._last_phase_id:
                    return ph, best_score
        candidates.sort(key=lambda p: (-len(p.must_hold), p.id))
        return candidates[0], best_score

    # ------- constraint checking -------

    def _check_must_hold(
        self, phase: Phase, sg_preds: set[Predicate]
    ) -> list[Violation]:
        """Report phase predicates missing beyond the configured tolerance."""
        out: list[Violation] = []
        for pred in phase.must_hold:
            key = (phase.id, str(pred))
            if pred not in sg_preds:
                self._broken_streak[key] = self._broken_streak.get(key, 0) + 1
                n = self._broken_streak[key]
                if n > self.tolerance_frames:
                    out.append(
                        Violation(
                            type="must_hold_broken",
                            description=f"must_hold predicate '{pred}' not satisfied",
                            predicate=str(pred),
                            phase_id=phase.id,
                            phase_name=phase.name,
                            consecutive_frames=n,
                        )
                    )
            else:
                self._broken_streak.pop(key, None)
        return out

    def _check_contact_irrelevant(self, sg: list[dict]) -> list[Violation]:
        """Report gripper contacts with objects outside the task object set."""
        present_objs: set[str] = set()
        for r in sg:
            if r.get("relation_type") != "contact":
                continue
            if r.get("subject_label") != "gripper":
                continue
            obj = r.get("object_label")
            if obj and obj not in self.task_relevant_objects:
                present_objs.add(obj)

        out: list[Violation] = []
        for obj in present_objs:
            pred_str = f"contact(gripper, {obj})"
            key = (-1, pred_str)
            self._broken_streak[key] = self._broken_streak.get(key, 0) + 1
            out.append(
                Violation(
                    type="contact_irrelevant",
                    description=f"gripper touched task-irrelevant object '{obj}'",
                    predicate=pred_str,
                    consecutive_frames=self._broken_streak[key],
                )
            )
        stale = [
            k for k in list(self._broken_streak.keys())
            if k[0] == -1 and k[1].startswith("contact(gripper, ")
            and not any(f"contact(gripper, {o})" == k[1] for o in present_objs)
        ]
        for k in stale:
            self._broken_streak.pop(k, None)
        return out

    # ------- main entry -------

    @staticmethod
    def _is_gripper_transitioning(sg: list[dict]) -> bool:
        for r in sg:
            if (
                r.get("relation_type") == "state"
                and r.get("subject_label") == "gripper"
                and r.get("object_value") == "transitioning"
            ):
                return True
        return False

    def step(self, step_idx: int, sg: list[dict]) -> MonitorReport:
        sg_preds = sg_as_predicate_set(sg)
        phase, score = self._classify_phase(sg_preds)
        violations: list[Violation] = []
        if not self._is_gripper_transitioning(sg):
            violations.extend(self._check_must_hold(phase, sg_preds))
        violations.extend(self._check_contact_irrelevant(sg))
        self._last_phase_id = phase.id
        return MonitorReport(
            step_idx=step_idx,
            phase_id=phase.id,
            phase_name=phase.name,
            phase_score=score,
            violations=violations,
        )


# ---------- smoke test ----------

if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Replay a trajectory json through TaskMonitor")
    ap.add_argument("spec", help="task spec json path")
    ap.add_argument("trajectory", help="episode json path (from openpi_libero_client)")
    args = ap.parse_args()

    monitor = TaskMonitor.from_spec(args.spec)
    monitor.reset()

    data = json.loads(Path(args.trajectory).read_text())
    last_phase = None
    total_viols = 0
    for entry in data["trajectory"]:
        rep = monitor.step(entry["step"], entry["sg"])
        if rep.phase_id != last_phase:
            print(f"[step {rep.step_idx:4d}] phase -> {rep.phase_id} ({rep.phase_name})  score={rep.phase_score:.2f}")
            last_phase = rep.phase_id
        for v in rep.violations:
            print(f"[step {rep.step_idx:4d}] {v}")
            total_viols += 1
    print(f"\nepisode done: {data.get('success')}  violations={total_viols}")
