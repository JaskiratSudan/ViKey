"""Small, dependency-free CSV export for ViKey performance summaries."""

import csv
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


METRICS_FILE = Path(__file__).resolve().parent.parent / "data" / "metrics_summary.csv"
FIELDS = [
    "timestamp_utc",
    "session_id",
    "source",
    "selected_pattern",
    "detected_frames",
    "correct_frames",
    "accuracy_pct",
    "avg_latency_ms",
    "avg_cpu_pct",
    "avg_memory_mb",
    "avg_correct_match_score",
    "max_correct_match_score",
]


def append_csv_row(path, fields, row):
    """Append a dictionary row to a CSV, creating its header when needed."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_header = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        if not has_header:
            writer.writeheader()
        writer.writerow(row)


def new_session_id():
    """Return a short identifier suitable for correlating one test run."""
    return uuid4().hex[:12]


def write_summary(
    *,
    session_id,
    source,
    selected_pattern,
    detected_frames,
    correct_frames,
    latencies_ms,
    cpu_percentages,
    memory_bytes,
    correct_match_scores,
):
    """Append one completed run to the shared metrics CSV and return its path."""
    METRICS_FILE.parent.mkdir(parents=True, exist_ok=True)
    has_header = METRICS_FILE.exists() and METRICS_FILE.stat().st_size > 0

    def average(values):
        return sum(values) / len(values) if values else 0.0

    accuracy = (correct_frames / detected_frames * 100) if detected_frames else 0.0
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "session_id": session_id,
        "source": source,
        "selected_pattern": selected_pattern,
        "detected_frames": detected_frames,
        "correct_frames": correct_frames,
        "accuracy_pct": f"{accuracy:.2f}",
        "avg_latency_ms": f"{average(latencies_ms):.1f}",
        "avg_cpu_pct": f"{average(cpu_percentages):.1f}",
        "avg_memory_mb": f"{average(memory_bytes) / (1024 * 1024):.2f}",
        "avg_correct_match_score": f"{average(correct_match_scores):.2f}",
        "max_correct_match_score": max(correct_match_scores, default=0),
    }

    with METRICS_FILE.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if not has_header:
            writer.writeheader()
        writer.writerow(row)

    return METRICS_FILE
