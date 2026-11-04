# ViKey Operator Manual

This manual describes the repeatable experiment workflow. The goal is to produce one auditable CSV row per authentication attempt, not just an aggregate score.

## 1. Prepare the setup

Use the same camera, polarizer, camera position, distance, background, and lighting for all comparisons. Close other applications that may use the camera. Record the camera ID and test date in the study notes.

Install the dependencies from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 2. Register keys

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe scripts\register.py
```

Use `c` to capture and `n` to move to the next key. Each capture creates templates and appends an event to `data/registration_log.csv`. Record the physical label yourself, for example `Key1`, alongside the generated pattern ID.

Registration is successful only when the expected ROI files are saved. The registration event is not an authentication trial.

## 3. Run genuine baseline authentication

Run from the `scripts` directory:

```powershell
cd scripts
..\.venv\Scripts\python.exe experiment_mode.py
```

Use a unique study ID such as `baseline-2026-11-04`. Select `original`, `genuine`, and the expected pattern ID. Use 10 trials per key, five seconds per trial. Present the same physical key for every trial. Keep camera and tag placement consistent.

Press Enter only when the operator and tag are ready. Do not move the tag during a trial. The program records `ACCEPT` only when the selected pattern remains detected for the configured two-second unlock delay. Otherwise it records `REJECT`.

## 4. Run environmental stress tests

Record the incubator temperature and exposure duration in the study notes. After stress exposure, allow the tag to reach the defined test temperature, then run the same number of trials with the same camera setup.

Use condition labels such as `incubator-30C` or `incubator-50C` and enter the temperature. Do not compare different temperatures or different keys as if they were a paired before/after result.

## 5. Run replay/security tests

For a phone test, use `phone-screen` as the input type. For a paper test, use `paper-print`. Use the same key image, display size or print size, distance, lighting, and number of trials as the genuine baseline.

For false-accept testing, set the expected pattern to the protected key while presenting a different physical key, phone replay, paper replay, or blank scene. These are impostor trials. The `ACCEPT` count from these trials is used for FAR.

## 6. Export and review

The main files are:

- `data/registration_log.csv`: registration captures
- `data/experiment_attempts.csv`: one row per authentication trial
- `data/metrics_summary.csv`: legacy run-level summaries

View attempts in PowerShell:

```powershell
Import-Csv ..\data\experiment_attempts.csv | Format-Table -AutoSize
```

For genuine trials:

```text
FRR = genuine REJECT trials / all genuine trials
```

For impostor or replay trials:

```text
FAR = impostor ACCEPT trials / all impostor trials
```

Do not calculate FAR or FRR from `detected_frames` or `correct_frames`; those are frame-level diagnostics, not trial decisions.

## 7. Minimum reporting table

For each key and condition, report number of trials, accepts, rejects, FRR or FAR, median time to unlock, median maximum match score, and the interquartile range. Report the exact match threshold and unlock delay used during collection.
