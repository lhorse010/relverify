"""Evaluate RoboFAC checkpoint on semantic_eval_client manifest rollouts.

This wrapper keeps the original RoboFAC evaluation script untouched, but exposes
the same manifest-based baseline used by the other semantic_eval_client methods.
"""

from __future__ import annotations

import pathlib
import sys


REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from semantic_eval_client.baselines.robofac_video_detector import main


if __name__ == "__main__":
    main()
