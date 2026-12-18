from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import os
import pathlib
import re
import subprocess
import sys
from collections import Counter

from vla_runtime.scene_graph_annotator import SceneGraphAnnotator


REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


@dataclasses.dataclass
class LiberoTaskContext:
    suite: str
    task_id: int
    task_key: str
    task_name: str
    language: str
    bddl_path: pathlib.Path
    focus_objects: list[str]
    initial_relations: list[str]
    goal_relations: list[str]


def _extract_block(text: str, tag: str) -> str:
    needle = f"(:{tag}"
    start = text.find(needle)
    if start < 0:
        raise ValueError(f"missing BDDL block: {tag}")
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[start:idx + 1]
    raise ValueError(f"unbalanced BDDL block: {tag}")


def _top_level_forms(block: str) -> list[str]:
    forms: list[str] = []
    depth = 0
    start = None
    for idx, ch in enumerate(block):
        if ch == "(":
            if depth == 0:
                start = idx
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0 and start is not None:
                forms.append(block[start:idx + 1])
                start = None
    return forms


def _block_body(block: str) -> str:
    first_space = block.find(" ")
    if first_space < 0:
        return ""
    return block[first_space + 1:-1].strip()


def _normalize_ws(text: str) -> str:
    return " ".join(text.split())


def _region_targets(text: str) -> dict[str, str]:
    block = _extract_block(text, "regions")
    out: dict[str, str] = {}
    for form in _top_level_forms(_block_body(block)):
        name_match = re.match(r"\(\s*([^\s()]+)", form)
        target_match = re.search(r"\(:target\s+([^\s()]+)\)", form)
        if name_match and target_match:
            out[name_match.group(1)] = target_match.group(1)
    return out


def _resolve_region_target(name: str, region_targets: dict[str, str]) -> str:
    if name in region_targets:
        return region_targets[name]
    for region_name, target in region_targets.items():
        if name.endswith("_" + region_name):
            return target
    return name


def _predicate_from_bddl_fact(head: str, args: list[str], region_targets: dict[str, str]) -> str | None:
    head = head.lower()
    if head == "on" and len(args) == 2:
        return f"on({args[0]}, {_resolve_region_target(args[1], region_targets)})"
    if head == "in" and len(args) == 2:
        return f"inside({args[0]}, {_resolve_region_target(args[1], region_targets)})"
    if head == "open" and len(args) == 1:
        return f"state({_resolve_region_target(args[0], region_targets)}, open)"
    if head == "close" and len(args) == 1:
        return f"state({_resolve_region_target(args[0], region_targets)}, closed)"
    if head == "turnon" and len(args) == 1:
        return f"state({args[0]}, open)"
    if head == "turnoff" and len(args) == 1:
        return f"state({args[0]}, closed)"
    return None


def _parse_fact_block(block: str, region_targets: dict[str, str]) -> list[str]:
    preds: list[str] = []
    body = _block_body(block)
    forms = _top_level_forms(body)
    if len(forms) == 1 and re.match(r"\(\s*And\b", forms[0], re.I):
        forms = _top_level_forms(forms[0][forms[0].find(" ") + 1:-1].strip())
    for form in forms:
        tokens = re.findall(r"[A-Za-z0-9_]+", form)
        if not tokens:
            continue
        pred = _predicate_from_bddl_fact(tokens[0], tokens[1:], region_targets)
        if pred is not None:
            preds.append(pred)
    return preds


def _most_common_surface(initial_relations: list[str]) -> str:
    counts = Counter()
    for rel in initial_relations:
        if rel.startswith("on("):
            target = rel.split(", ", 1)[1][:-1]
            counts[target] += 1
    if not counts:
        raise ValueError("no supporting surface found in initial relations")
    return counts.most_common(1)[0][0]


def load_task_context(suite_name: str, task_id: int) -> LiberoTaskContext:
    try:
        from libero.libero import benchmark, get_libero_path
    except ImportError as exc:
        raise RuntimeError(
            "Failed to import LIBERO. Set PYTHONPATH to your local LIBERO checkout first."
        ) from exc

    suite = benchmark.get_benchmark_dict()[suite_name]()
    task = suite.get_task(task_id)
    bddl_path = pathlib.Path(get_libero_path("bddl_files")) / suite_name / task.bddl_file
    text = bddl_path.read_text()
    region_targets = _region_targets(text)
    language_match = re.search(r"\(:language\s+(.+?)\)", text, re.S)
    obj_block = _extract_block(text, "obj_of_interest")
    init_block = _extract_block(text, "init")
    goal_block = _extract_block(text, "goal")
    focus_objects = [tok for tok in re.findall(r"[A-Za-z0-9_]+", _block_body(obj_block))]
    initial_relations = _parse_fact_block(init_block, region_targets)
    goal_relations = _parse_fact_block(goal_block, region_targets)
    return LiberoTaskContext(
        suite=suite_name,
        task_id=task_id,
        task_key=f"{suite_name}_task{task_id}",
        task_name=task.name,
        language=_normalize_ws(language_match.group(1)) if language_match else task.language,
        bddl_path=bddl_path,
        focus_objects=focus_objects,
        initial_relations=initial_relations,
        goal_relations=goal_relations,
    )


def default_trace_dir(task_id: int) -> pathlib.Path:
    return REPO_ROOT / "sg_outputs" / f"libero_10_task{task_id:02d}"


def default_notes_path(task_id: int) -> pathlib.Path:
    return REPO_ROOT / "docs" / "experiments" / "00_task_notes" / f"libero10_task{task_id:02d}_notes.md"


def default_spec_path(task_id: int) -> pathlib.Path:
    return REPO_ROOT / "task_specs" / f"libero_10_task{task_id}.json"


def default_annotator_spec(task_id: int) -> str | None:
    mapping = {
        0: "vla_runtime.annotators.libero_10_task00_annotator:Task00SceneGraphAnnotator",
        1: "vla_runtime.annotators.libero_10_task01_annotator:Task01SceneGraphAnnotator",
        2: "vla_runtime.annotators.libero_10_task02_annotator:Task02SceneGraphAnnotator",
        3: "vla_runtime.annotators.libero_10_task03_annotator:Task03SceneGraphAnnotator",
        4: "vla_runtime.annotators.libero_10_task04_annotator:Task04SceneGraphAnnotator",
        5: "vla_runtime.annotators.libero_10_task05_annotator:Task05SceneGraphAnnotator",
        6: "vla_runtime.annotators.libero_10_task06_annotator:Task06SceneGraphAnnotator",
        7: "vla_runtime.annotators.libero_10_task07_annotator:Task07SceneGraphAnnotator",
        8: "vla_runtime.annotators.libero_10_task08_annotator:Task08SceneGraphAnnotator",
        9: "vla_runtime.annotators.libero_10_task09_annotator:Task09SceneGraphAnnotator",
    }
    return mapping.get(task_id)


def load_annotator_class(specifier: str | None):
    if not specifier:
        return SceneGraphAnnotator
    if specifier.endswith(".py"):
        path = pathlib.Path(specifier).resolve()
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise ValueError(f"failed to load annotator module from {path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        class_candidates = []
        for name, value in vars(module).items():
            if not isinstance(value, type):
                continue
            if not issubclass(value, SceneGraphAnnotator):
                continue
            if value is SceneGraphAnnotator:
                continue
            if value.__module__ != module.__name__:
                continue
            class_candidates.append((name, value))
        for preferred in ("TaskAnnotator",):
            for name, value in class_candidates:
                if name == preferred:
                    return value
        if len(class_candidates) == 1:
            return class_candidates[0][1]
        for name, value in class_candidates:
            if name.endswith("SceneGraphAnnotator"):
                return value
        if hasattr(module, "SceneGraphAnnotator") and module.SceneGraphAnnotator is not SceneGraphAnnotator:
            return module.SceneGraphAnnotator
        raise ValueError(f"no annotator class found in {path}")
    module_name, _, class_name = specifier.partition(":")
    module = importlib.import_module(module_name)
    return getattr(module, class_name or "SceneGraphAnnotator")


def default_surface(ctx: LiberoTaskContext) -> str:
    surface = _most_common_surface(ctx.initial_relations)
    return "table" if surface == "kitchen_table" else surface


def default_mujoco_gl_backend() -> str:
    if sys.platform == "darwin":
        return "cgl"
    if sys.platform.startswith("linux"):
        return "egl"
    return "glfw"


def ensure_libero_env_defaults(libero_root: str | None = None) -> None:
    candidate = (
        libero_root
        or os.environ.get("LIBERO_ROOT")
        or os.path.expanduser("~/LIBERO")
    )
    if candidate and os.path.exists(candidate):
        current = os.environ.get("PYTHONPATH", "")
        if candidate not in current.split(os.pathsep):
            os.environ["PYTHONPATH"] = candidate if not current else candidate + os.pathsep + current
        if candidate not in sys.path:
            sys.path.insert(0, candidate)
    os.environ.setdefault("NUMBA_CACHE_DIR", "/tmp/numba_cache")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    if os.environ.get("MUJOCO_GL") == "cgl" and sys.platform != "darwin":
        os.environ["MUJOCO_GL"] = default_mujoco_gl_backend()
    else:
        os.environ.setdefault("MUJOCO_GL", default_mujoco_gl_backend())


def ensure_running_in_libero_conda_env(env_name: str | None = None) -> None:
    """Re-exec the current script inside the expected conda env when needed."""
    env_name = env_name or os.environ.get("SEMANTIC_EVAL_CONDA_ENV", "semantic_eval")
    if os.environ.get("CONDA_DEFAULT_ENV") == env_name:
        return
    if os.environ.get("_VLA_LIBERO_REEXEC") == "1":
        return
    conda_exe = os.environ.get("CONDA_EXE", "conda")
    cmd = [conda_exe, "run", "--no-capture-output", "-n", env_name, "python", *sys.argv]
    env = dict(os.environ)
    env["_VLA_LIBERO_REEXEC"] = "1"
    raise SystemExit(subprocess.run(cmd, env=env, check=False).returncode)
