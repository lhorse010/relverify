"""Reproduce Figure 3 from the human review and check the recorded step sets."""

import argparse
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean

from openpyxl import load_workbook

CLIENT = Path(__file__).resolve().parents[1]
ROOT = CLIENT.parent
DATA = CLIENT / "data"
INDEX = ROOT / "data/videos/simulation/index.jsonl"


def descriptions(value):
    """Read every step ID and retain object identifiers in its description."""
    parts = re.split(r"\b(\d+)\s*:", value or "")
    if parts[0].strip():
        raise ValueError(f"Unrecognized step text: {value}")
    steps = {}
    for i, text in zip(parts[1::2], parts[2::2], strict=True):
        if int(i) in steps:
            raise ValueError(f"Duplicate step ID {i}: {value}")
        steps[int(i)] = " ".join(text.lower().split()).rstrip(".")
    return steps


def score(row, prediction):
    review, _, _, _, plan, monitor, human, agree, partial = row[:9]
    names = descriptions(plan)
    monitor_steps, human_steps = descriptions(monitor), descriptions(human)
    for column, steps in (("F", monitor_steps), ("G", human_steps)):
        for step_id, text in steps.items():
            if names.get(step_id) != text:
                raise ValueError(f"{review}: {column} step {step_id} disagrees with the plan in E")
    predicted, annotated = set(monitor_steps), set(human_steps)
    if predicted != set(prediction["terminal"]["definitely_completed_step_ids"]):
        raise ValueError(f"{review}: workbook F and final prediction differ")

    # H is the human agreement judgment. Column I provides IoU on disagreements.
    iou = 1.0 if agree == 1 else partial
    if agree not in (0, 1) or not isinstance(iou, (float, int)) or not 0 <= iou <= 1:
        raise ValueError(f"{review}: invalid H/I score")
    union = predicted | annotated
    observed = len(predicted & annotated) / len(union) if union else 1.0
    if agree != (predicted == annotated) or not math.isclose(iou, observed):
        raise ValueError(f"{review}: step descriptions and H/I disagree, check the review")
    return agree, iou


def report(label, rows):
    matches = sum(v[0] for v in rows)
    print(f"{label:10} {matches:3}/{len(rows):3}  PSEM {matches/len(rows):.1%}  "
          f"PSIoU {mean(v[1] for v in rows):.4%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=DATA / "step_tracking_human_review/simulation_step_tracking_review.xlsx")
    parser.add_argument("--results", type=Path,
                        default=DATA / "relverify_eval/simulation/episode_results.jsonl")
    parser.add_argument("--check-videos", action="store_true", help="Verify the 500 MP4 checksums.")
    args = parser.parse_args()
    predictions = {}
    for line in args.results.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["episode_id"] in predictions:
            raise ValueError(f"Duplicate prediction: {item['episode_id']}")
        predictions[item["episode_id"]] = item
    videos = {}
    for line in INDEX.read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["review_id"] in videos:
            raise ValueError(f"Duplicate review: {item['review_id']}")
        videos[item["review_id"]] = item

    workbook = load_workbook(args.input, read_only=True, data_only=True)
    overall = []
    for sheet in workbook:
        rows = []
        for row in sheet.iter_rows(min_row=2, max_col=9, values_only=True):
            video = videos.pop(row[0])
            result = predictions.pop(video["episode_id"])
            path = ROOT / video["video_path"]
            if (video["task_id"] != row[1] or result["task_id"] != row[1]
                    or Path(row[3]).name != f"ep{result['episode_idx']:03}_{path.name}"
                    or path.stem != video["episode_id"].removeprefix(f"libero_10_task{row[1]:02}_")):
                raise ValueError(f"{row[0]}: video and prediction identifiers disagree")
            if args.check_videos and hashlib.sha256(path.read_bytes()).hexdigest() != video["sha256"]:
                raise ValueError(f"{path}: checksum mismatch, check your Git LFS download")
            rows.append(score(row, result))
        if len(rows) != 50:
            raise ValueError(f"{sheet.title}: expected 50 reviews")
        report(sheet.title, rows)
        overall.extend(rows)
    workbook.close()
    if videos or predictions or len(overall) != 500:
        raise ValueError("Expected 500 matched reviews, video entries and predictions")
    report("Overall", overall)


if __name__ == "__main__":
    main()
