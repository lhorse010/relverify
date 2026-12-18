# LIBERO-10 videos

[simulation/index.jsonl](simulation/index.jsonl) contains one record per
execution. Search by the workbook's `review_id` or the trace's `episode_id`
and open `video_path` relative to the repository root.

For example, from the repository root:

```bash
grep '"review_id": "R0001"' data/videos/simulation/index.jsonl
```

The 500 recordings are the original 10 fps simulation MP4s. Column D in the
review workbook refers to faster playback copies used during review. The
index maps these records to the original recordings. The two playback rates
have different timestamps.

To download and verify the recordings, install Git LFS and run these commands
from the repository root.

```bash
git lfs install --local
git lfs pull --include="data/videos/simulation/**"
python semantic_eval_client/analysis/summarize_simulation_step_tracking_review.py --check-videos
```

The optional check reads each file and compares its SHA-256 digest against
the index. The metric scripts can run without downloading the MP4s.
