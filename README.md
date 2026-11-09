# ViKey: Secure Door Access with Passive Light-Based Optical Tags
**ViKey** is a low-cost, passive authentication system for door access control using visible light backscatter. It employs 3D position-dependent optical patterns created by layered transparent tapes and polarizing films. These patterns are invisible to the human eye and captured by a polarized camera, enabling secure, contactless access without biometrics or RF signals.

---

## Repository Structure

| Folder                     | Description                     |
|---------------------------|---------------------------------|
| `assets/`            | inference, register.png |
| `data/`       | accuracy, latency, computing overhead data  |
| `patterns/` | vikey patterns  |
| `scripts/`          | computer-vision workflow    |

---

## Features

- Passive and revocable visible-light authentication
- Infinite key space using layered tape birefringence
- Lightweight computer vision-based pattern recognition
- Resistant to spoofing, cloning, and replay attacks
- Minimal hardware: commercial webcam + polarizer



---

## Tooling

- **Tag Design**: 3D printed base + polarizer + adhesive tape layers
- **Pattern Recognition**: Python (OpenCV, SIFT, CLAHE)
- **UI**: Tkinter for real-time reader interface
- **Camera**: USB webcam with a mounted polarizing film
---

## Getting Started

```bash
git clone https://github.com/JaskiratSudan/ViKey.git
cd scripts
```

---

## Metrics Export

`scripts/experiments.py` records a summary for each run automatically. `scripts/auth.py`
offers the same export when you answer `y` to its recording prompt. Both append to
`data/metrics_summary.csv`, which can be opened directly in Excel or any CSV tool.

Each row includes the UTC timestamp, session ID, selected pattern, detection accuracy,
average latency, process CPU and memory use, and average/maximum SIFT match score.

For reproducible per-trial evaluation, use `scripts/experiment_mode.py` and follow
[`OPERATOR_MANUAL.md`](OPERATOR_MANUAL.md). It writes one row per authentication trial
to `data/experiment_attempts.csv`, including the final ACCEPT/REJECT decision, unlock
event, score statistics, and timing. Registration captures are recorded in
`data/registration_log.csv`.

For normal operator use, run `scripts/experiment_gui.py` from an IDE or terminal. It opens
a desktop interface for the accuracy grid, paired environmental test, and replay/security
test. The `Start next trial` button makes every condition change explicit.
