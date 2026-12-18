from __future__ import annotations

import os
import pathlib
import sys


PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent
VENDOR_ROOT = PACKAGE_ROOT / "vendor"


def _existing_paths(paths: list[pathlib.Path]) -> list[pathlib.Path]:
    return [path for path in paths if path.exists()]


def _libero_paths() -> list[pathlib.Path]:
    home = pathlib.Path.home()
    candidates = [
        pathlib.Path(os.environ["LIBERO_ROOT"]) if os.environ.get("LIBERO_ROOT") else None,
        home / "LIBERO",
    ]
    return _existing_paths([path for path in candidates if path is not None])


def _openpi_paths() -> list[pathlib.Path]:
    home = pathlib.Path.home()
    roots: list[pathlib.Path] = []
    if os.environ.get("OPENPI_CLIENT_ROOT"):
        roots.append(pathlib.Path(os.environ["OPENPI_CLIENT_ROOT"]))
    if os.environ.get("OPENPI_ROOT"):
        roots.append(pathlib.Path(os.environ["OPENPI_ROOT"]) / "packages" / "openpi-client")
    roots.extend(
        [
            PACKAGE_ROOT.parent / "packages" / "openpi-client",
            home / "openpi" / "packages" / "openpi-client",
        ]
    )

    paths: list[pathlib.Path] = []
    for root in roots:
        paths.append(root)
        paths.append(root / "src")
    return _existing_paths(paths)


def configure_imports() -> None:
    """Make the client bundle importable when only semantic_eval_client is copied."""
    paths = [
        PACKAGE_ROOT.parent,
        VENDOR_ROOT,
        *_libero_paths(),
        *_openpi_paths(),
    ]
    for path in paths:
        text = str(path)
        if path.exists() and text not in sys.path:
            sys.path.insert(0, text)
    os.environ.setdefault("SEMANTIC_EVAL_CLIENT_ROOT", str(PACKAGE_ROOT))


def bundled_path(*parts: str) -> pathlib.Path:
    return PACKAGE_ROOT.joinpath(*parts)


def vendor_path(*parts: str) -> pathlib.Path:
    return VENDOR_ROOT.joinpath(*parts)
