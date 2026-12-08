#!/usr/bin/env python3
"""Repeatable ViKey trials with one CSV row per authentication attempt."""

import math
import os
import queue
import time
from pathlib import Path

import cv2
import numpy as np
import psutil

from metrics import append_csv_row, new_session_id

TEMPLATE_DIR = Path(__file__).resolve().parent.parent / "patterns" / "circle"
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
    "timestamp_utc", "study_id", "session_id", "trial_id", "mode", "expected_pattern",
    "condition", "phase", "light_condition", "distance_cm", "input_type", "temperature_c",
    "replicate", "duration_s", "decision",
    "unlock_event", "total_camera_frames", "candidate_frames", "correct_frames",
    "wrong_pattern_frames", "mean_processing_latency_ms", "p95_processing_latency_ms",
    "time_to_first_correct_ms", "time_to_unlock_ms", "mean_best_match_score",
    "max_best_match_score", "mean_expected_match_score", "max_expected_match_score",
    "match_threshold", "unlock_delay_s", "led_mode", "led_state", "led_available",
    "led_on_frames", "led_on_fraction", "mean_brightness", "cpu_percent", "memory_mb",
]

LED_BRIGHTNESS_THRESHOLD = 45.0


class LEDController:
    """Optional serial LED hook. Adapt set() if the LED uses another protocol."""

    def __init__(self, port="", baud=115200, required=False):
        self.available = False
        self.serial = None
        if not port:
            if required:
                raise ValueError("A serial port is required to control the LED.")
            return
        try:
            import serial
            self.serial = serial.Serial(port, baudrate=baud, timeout=1)
            self.available = True
            if required:
                time.sleep(2)
        except Exception as exc:
            if required:
                raise RuntimeError(f"Unable to open LED serial port {port}: {exc}") from exc
            print(f"LED unavailable ({exc}); trials will continue and log the request.")

    def set(self, enabled):
        if self.serial is not None:
            self.serial.write(("ON\n" if enabled else "OFF\n").encode("ascii"))

    def close(self):
        self.set(False)
        if self.serial is not None:
            self.serial.close()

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


def _publish_preview(preview_queue, frame):
    if preview_queue is None:
        return
    try:
        preview_queue.put_nowait(frame)
    except queue.Full:
        try:
            preview_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            preview_queue.put_nowait(frame)
        except queue.Full:
            pass


def run_low_light_monitor(camera_index, threshold, led_controller, stop_event,
                          preview_queue=None, report=None):
    report = report or print
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open webcam at camera index {camera_index}.")

    led_state = None
    try:
        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Camera stopped returning frames.")
            brightness = float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean())
            led_on = brightness < threshold
            if led_on != led_state:
                led_controller.set(led_on)
                led_state = led_on
                report(f"Mean brightness {brightness:.1f}; LED {'ON' if led_on else 'OFF'}.")

            display = frame.copy()
            cv2.putText(
                display,
                f"Brightness {brightness:.1f} | threshold {threshold:.1f} | LED {'ON' if led_on else 'OFF'}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
            )
            _publish_preview(preview_queue, display)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        led_controller.set(False)


def run_trial(expected, condition, input_type, temperature, duration_s, study_id, trial_id,
              original_map, templates, *, mode, phase="", light_condition="", distance_cm="",
              replicate=1, led_mode="off", led_controller=None, stop_event=None,
              preview_queue=None, report=None, camera_index=1):
    report = report or print
    cap = cv2.VideoCapture(camera_index)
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
    brightness_values = []
    led_on_frames = 0
    led_state = False
    total_frames = candidate_frames = correct_frames = wrong_frames = 0

    report(f"Trial {trial_id}: present {input_type} for {duration_s:.1f}s.")
    while time.perf_counter() - started < duration_s and not (stop_event and stop_event.is_set()):
        loop_started = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        total_frames += 1
        height, width = frame.shape[:2]
        resized = cv2.resize(frame, (FRAME_WIDTH, int(height * FRAME_WIDTH / width)))
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        brightness = float(gray.mean())
        brightness_values.append(brightness)
        led_on = led_mode == "on" or (led_mode == "auto" and brightness < LED_BRIGHTNESS_THRESHOLD)
        if led_on:
            led_on_frames += 1
        if led_controller is not None and led_on != led_state:
            led_controller.set(led_on)
            led_state = led_on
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
        text = f"{mode} | {expected} | {input_type} | {condition} | {'ACCEPT' if unlocked_at else 'waiting'}"
        cv2.putText(display, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(display, f"Score {frame_score} / threshold {MATCH_THRESHOLD}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        if preview_queue is not None:
            preview_queue.put(display.copy())
        else:
            cv2.imshow("ViKey Experiment Mode", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()
    if led_controller is not None:
        led_controller.set(False)
    elapsed = max((time.perf_counter() - started) * 1000, 1.0)
    row = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "study_id": study_id, "session_id": new_session_id(), "trial_id": trial_id,
        "mode": mode,
        "expected_pattern": expected, "condition": condition, "input_type": input_type,
        "phase": phase, "light_condition": light_condition, "distance_cm": distance_cm,
        "temperature_c": temperature, "replicate": replicate,
        "duration_s": f"{elapsed / 1000:.2f}",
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
        "led_mode": led_mode,
        "led_state": "on" if led_on_frames == total_frames and total_frames else ("on/off" if led_on_frames else "off"),
        "led_available": int(led_controller is not None and led_controller.available),
        "led_on_frames": led_on_frames,
        "led_on_fraction": f"{led_on_frames / total_frames if total_frames else 0:.3f}",
        "mean_brightness": f"{np.mean(brightness_values) if brightness_values else 0:.2f}",
        "cpu_percent": f"{process.cpu_percent(None):.1f}",
        "memory_mb": f"{process.memory_info().rss / (1024 * 1024):.2f}",
    }
    append_csv_row(Path(__file__).resolve().parent.parent / "data" / "experiment_attempts.csv", ATTEMPT_FIELDS, row)
    report(f"{trial_id}: {row['decision']} | first correct {row['time_to_first_correct_ms']} ms | unlock {row['time_to_unlock_ms']} ms | max score {row['max_expected_match_score']}")
    return row


def csv_list(prompt, default):
    value = input(f"{prompt} [{default}]: ").strip()
    return [item.strip() for item in (value or default).split(",") if item.strip()]


def make_led():
    port = input("LED serial port, blank for logging-only [blank]: ").strip()
    baud = int(input("LED baud [115200]: ").strip() or "115200")
    return LEDController(port, baud)


def run_accuracy(study_id, original_map, templates):
    keys = csv_list(f"Pattern IDs {sorted(original_map)}", ",".join(sorted(original_map)))
    lights = csv_list("Light conditions", "low,medium,bright")
    distances = csv_list("Distances in cm", "20,40,60")
    repeats = int(input("Replicates per key-light-distance cell [3]: ").strip() or "3")
    duration = float(input("Seconds per trial [5]: ").strip() or "5")
    led_mode = input("LED mode [off/on/auto]: ").strip().lower() or "auto"
    led = make_led() if led_mode in {"on", "auto"} else LEDController()
    try:
        for key in keys:
            if key not in original_map:
                print(f"Skipping unavailable pattern {key}")
                continue
            for light in lights:
                for distance in distances:
                    for replicate in range(1, repeats + 1):
                        trial = f"{study_id}-accuracy-{key}-{light}-{distance}-{replicate:02d}"
                        input(f"Ready for {trial}; press Enter to start...")
                        run_trial(key, f"accuracy-{light}-{distance}cm", "genuine", "", duration,
                                  study_id, trial, original_map, templates, mode="accuracy",
                                  light_condition=light, distance_cm=distance, replicate=replicate,
                                  led_mode=led_mode, led_controller=led)
    finally:
        led.close()


def run_stress(study_id, original_map, templates):
    keys = csv_list(f"Pattern IDs {sorted(original_map)}", ",".join(sorted(original_map)))
    temperature = input("Stress temperature in C: ").strip()
    repeats = int(input("Replicates per phase and key [3]: ").strip() or "3")
    duration = float(input("Seconds per trial [5]: ").strip() or "5")
    led_mode = input("LED mode [off/on/auto]: ").strip().lower() or "auto"
    led = make_led() if led_mode in {"on", "auto"} else LEDController()
    try:
        for phase, condition in (("before", "original"), ("after", f"incubator-{temperature}C")):
            print(f"--- {phase.upper()} phase ---")
            for key in keys:
                if key not in original_map:
                    continue
                for replicate in range(1, repeats + 1):
                    trial = f"{study_id}-stress-{phase}-{key}-{replicate:02d}"
                    input(f"Ready for {trial}; press Enter to start...")
                    trial_temperature = temperature if phase == "after" else ""
                    run_trial(key, condition, "genuine", trial_temperature, duration, study_id, trial,
                              original_map, templates, mode="environmental", phase=phase,
                              replicate=replicate, led_mode=led_mode, led_controller=led)
    finally:
        led.close()


def run_security(study_id, original_map, templates):
    key = input(f"Protected pattern ID {sorted(original_map)}: ").strip()
    if key not in original_map:
        raise SystemExit("Protected pattern is not available in patterns/circle.")
    inputs = csv_list("Input types", "genuine,phone-screen,paper-print,wrong-key,blank")
    repeats = int(input("Replicates per input type [10]: ").strip() or "10")
    duration = float(input("Seconds per trial [5]: ").strip() or "5")
    led_mode = input("LED mode [off/on/auto]: ").strip().lower() or "auto"
    led = make_led() if led_mode in {"on", "auto"} else LEDController()
    try:
        for input_type in inputs:
            for replicate in range(1, repeats + 1):
                trial = f"{study_id}-security-{input_type}-{replicate:02d}"
                input(f"Ready for {trial}; press Enter to start...")
                run_trial(key, f"security-{input_type}", input_type, "", duration, study_id, trial,
                          original_map, templates, mode="security", phase="", replicate=replicate,
                          led_mode=led_mode, led_controller=led)
    finally:
        led.close()


def main():
    original_map, templates = load_templates()
    if not templates:
        raise SystemExit("No templates found. Run registration first.")
    print("ViKey Experiment Mode")
    print("1. Accuracy grid: key x light x distance x replicates")
    print("2. Environmental stress: before versus after incubator exposure")
    print("3. Security/replay: genuine, phone, print, wrong-key, blank")
    mode = input("Choose experiment [1/2/3]: ").strip()
    study_id = input("Study ID [vikey-study-01]: ").strip() or "vikey-study-01"
    print("Keep camera, distance, lighting, and tag orientation consistent within each comparison.")
    if mode == "1":
        run_accuracy(study_id, original_map, templates)
    elif mode == "2":
        run_stress(study_id, original_map, templates)
    elif mode == "3":
        run_security(study_id, original_map, templates)
    else:
        raise SystemExit("Choose 1, 2, or 3.")
    print("Completed. Results: data/experiment_attempts.csv")


if __name__ == "__main__":
    main()
