#!/usr/bin/env python3
"""Repeatable ViKey trials with one CSV row per authentication attempt."""

import csv
import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from metrics import append_csv_row, new_session_id

TEMPLATE_DIR = "../patterns/circle"
FRAME_WIDTH = 960
MATCH_THRESHOLD = 5
RATIO_THRESH = 0.85
FLANN_TREES = 5
FLANN_CHECKS = 1500
SIFT_MAX_FEATURES = 2000
HOLD_FRAMES_MAX = 5
UNLOCK_DELAY = 2.0
FIXED_SIZE = (200, 200)
BILATERAL_PARAMS = (5, 75, 75)
NLM_PARAMS = {"h": 10, "templateWindowSize": 7, "searchWindowSize": 21}
CLAHE_CLIP = 2.0
CLAHE_GRID = (8, 8)
MIN_AREA = 500
CIRCULARITY_THRESH = 0.7

ATTEMPT_FIELDS = [
    "timestamp_utc", "study_id", "session_id", "trial_id", "expected_pattern",
    "condition", "input_type", "temperature_c", "duration_s", "decision",
    "unlock_event", "total_camera_frames", "candidate_frames", "correct_frames",
    "wrong_pattern_frames", "mean_processing_latency_ms", "p95_processing_latency_ms",
    "time_to_first_correct_ms", "time_to_unlock_ms", "mean_best_match_score",
    "max_best_match_score", "mean_expected_match_score", "max_expected_match_score",
    "match_threshold", "unlock_delay_s", "cpu_percent", "memory_mb",
]

cv2.setUseOptimized(True)
cv2.setNumThreads(4)
sift = cv2.SIFT_create(nfeatures=SIFT_MAX_FEATURES)
flann = cv2.FlannBasedMatcher(dict(algorithm=1, trees=FLANN_TREES), dict(checks=FLANN_CHECKS))


def preprocess(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = cv2.bilateralFilter(s, *BILATERAL_PARAMS)
    v = cv2.fastNlMeansDenoising(v, None, **NLM_PARAMS)
    den = cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR)
    lab = cv2.cvtColor(den, cv2.COLOR_BGR2Lab)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=CLAHE_CLIP, tileGridSize=CLAHE_GRID).apply(l)
    proc = cv2.resize(cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_Lab2BGR), FIXED_SIZE)
    return proc


def is_circle(cnt):
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    return area >= MIN_AREA and peri > 0 and 4 * math.pi * area / (peri * peri) >= CIRCULARITY_THRESH


def load_templates():
    original_map = {}
    templates = []
    for name in sorted(os.listdir(TEMPLATE_DIR)):
        folder = os.path.join(TEMPLATE_DIR, name)
        if not os.path.isdir(folder) or not name.startswith("pat_"):
            continue
        pid = name.split("_", 1)[1]
        for filename in sorted(os.listdir(folder)):
            if filename.endswith(".png") and "_crop" not in filename:
                image = cv2.imread(os.path.join(folder, filename))
                if image is not None:
                    original_map[pid] = preprocess(image)
                    break
        for filename in sorted(os.listdir(folder)):
            image = cv2.imread(os.path.join(folder, filename))
            if image is None:
                continue
            channels = cv2.split(preprocess(image))
            descriptors = []
            for channel in channels:
                _, desc = sift.detectAndCompute(channel, None)
                descriptors.append(desc if desc is not None else np.zeros((0, 128), dtype=np.float32))
            templates.append({"pattern_id": pid, "desc_ch": descriptors})
    return original_map, templates


def detect_raw(desc2_list, templates):
    counts = {}
    for template in templates:
        total = 0
        for desc_t, desc2 in zip(template["desc_ch"], desc2_list):
            if len(desc_t) < 2 or len(desc2) < 2:
                continue
            matches = flann.knnMatch(desc_t, desc2, k=2)
            total += sum(m.distance < RATIO_THRESH * n.distance for m, n in matches)
        counts[template["pattern_id"]] = total
    if not counts:
        return None, 0, counts
    best_pid = max(counts, key=counts.get)
    best_score = counts[best_pid]
    return (best_pid if best_score >= MATCH_THRESHOLD else None), best_score, counts


def percentile(values, p):
    return float(np.percentile(values, p)) if values else 0.0


def run_trial(expected, condition, input_type, temperature, duration_s, study_id, trial_id, original_map, templates):
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open webcam")
    process = psutil.Process(os.getpid())
    process.cpu_percent(None)
    started = time.perf_counter()
    first_correct = None
    unlocked_at = None
    detection_start = None
    hold = 0
    processing_ms = []
    best_scores = []
    expected_scores = []
    total_frames = candidate_frames = correct_frames = wrong_frames = 0

    print(f"Trial {trial_id}: present {input_type} for {duration_s:.1f}s. Press q to stop early.")
    while time.perf_counter() - started < duration_s:
        loop_started = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        total_frames += 1
        height, width = frame.shape[:2]
        resized = cv2.resize(frame, (FRAME_WIDTH, int(height * FRAME_WIDTH / width)))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (7, 7), 0), 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_pid = None
        frame_score = 0
        frame_expected_score = 0
        for contour in contours:
            if not is_circle(contour):
                continue
            x, y, w, h = cv2.boundingRect(contour)
            roi = resized[y:y+h, x:x+w]
            channels = cv2.split(preprocess(roi))
            descs = []
            for channel in channels:
                _, desc = sift.detectAndCompute(channel, None)
                descs.append(desc if desc is not None else np.zeros((0, 128), dtype=np.float32))
            pid, score, counts = detect_raw(descs, templates)
            if score > frame_score:
                frame_pid, frame_score = pid, score
            frame_expected_score = max(frame_expected_score, counts.get(expected, 0))
        if frame_score >= MATCH_THRESHOLD:
            candidate_frames += 1
            best_scores.append(frame_score)
            expected_scores.append(frame_expected_score)
            if frame_pid == expected:
                correct_frames += 1
                if first_correct is None:
                    first_correct = (time.perf_counter() - started) * 1000
            else:
                wrong_frames += 1
        if frame_pid == expected:
            if detection_start is None:
                detection_start = time.perf_counter()
            hold = HOLD_FRAMES_MAX
        else:
            hold = max(hold - 1, 0)
            if hold == 0:
                detection_start = None
        if detection_start and time.perf_counter() - detection_start >= UNLOCK_DELAY and unlocked_at is None:
            unlocked_at = (time.perf_counter() - started) * 1000
        processing_ms.append((time.perf_counter() - loop_started) * 1000)
        display = resized.copy()
        text = f"Expected {expected} | {input_type} | {condition} | {'ACCEPT' if unlocked_at else 'waiting'}"
        cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(display, f"Score {frame_score} / threshold {MATCH_THRESHOLD}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.imshow("ViKey Experiment Mode", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()
    elapsed = max((time.perf_counter() - started) * 1000, 1.0)
    row = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "study_id": study_id, "session_id": new_session_id(), "trial_id": trial_id,
        "expected_pattern": expected, "condition": condition, "input_type": input_type,
        "temperature_c": temperature, "duration_s": f"{elapsed / 1000:.2f}",
        "decision": "ACCEPT" if unlocked_at is not None else "REJECT",
        "unlock_event": int(unlocked_at is not None), "total_camera_frames": total_frames,
        "candidate_frames": candidate_frames, "correct_frames": correct_frames,
        "wrong_pattern_frames": wrong_frames,
        "mean_processing_latency_ms": f"{np.mean(processing_ms) if processing_ms else 0:.2f}",
        "p95_processing_latency_ms": f"{percentile(processing_ms, 95):.2f}",
        "time_to_first_correct_ms": f"{first_correct or 0:.1f}",
        "time_to_unlock_ms": f"{unlocked_at or 0:.1f}",
        "mean_best_match_score": f"{np.mean(best_scores) if best_scores else 0:.2f}",
        "max_best_match_score": max(best_scores, default=0),
        "mean_expected_match_score": f"{np.mean(expected_scores) if expected_scores else 0:.2f}",
        "max_expected_match_score": max(expected_scores, default=0),
        "match_threshold": MATCH_THRESHOLD, "unlock_delay_s": UNLOCK_DELAY,
        "cpu_percent": f"{process.cpu_percent(None):.1f}",
        "memory_mb": f"{process.memory_info().rss / (1024 * 1024):.2f}",
    }
    append_csv_row(Path(__file__).resolve().parent.parent / "data" / "experiment_attempts.csv", ATTEMPT_FIELDS, row)
    print(f"{trial_id}: {row['decision']} | first correct {row['time_to_first_correct_ms']} ms | unlock {row['time_to_unlock_ms']} ms | max score {row['max_expected_match_score']}")


def main():
    original_map, templates = load_templates()
    if not templates:
        raise SystemExit("No templates found. Run registration first.")
    print("ViKey experiment mode. One CSV row will be written per trial.")
    study_id = input("Study ID [vikey-study-01]: ").strip() or "vikey-study-01"
    condition = input("Condition [original / incubator-50C / phone-replay / print-replay]: ").strip() or "original"
    input_type = input("Input type [genuine / wrong-key / phone-screen / paper-print / blank]: ").strip() or "genuine"
    temperature = input("Temperature in C [leave blank if not applicable]: ").strip() or ""
    expected = input(f"Expected pattern ID {sorted(original_map)}: ").strip()
    if expected not in original_map:
        raise SystemExit("Expected pattern is not available in patterns/circle.")
    trials = int(input("Number of trials [10]: ").strip() or "10")
    duration = float(input("Seconds per trial [5]: ").strip() or "5")
    print("Keep camera, distance, lighting, and tag orientation consistent across a comparison.")
    for number in range(1, trials + 1):
        input(f"Press Enter when ready for trial {number}/{trials}...")
        run_trial(expected, condition, input_type, temperature, duration, study_id, f"{study_id}-{number:03d}", original_map, templates)
    print("Completed. Results: data/experiment_attempts.csv")


if __name__ == "__main__":
    main()
