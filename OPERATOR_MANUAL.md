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

## 3. Choose an experiment mode

For normal operation, run `scripts/experiment_gui.py` from your IDE or terminal. Select the experiment type, type or select the parameters, and use Start/Stop in the window. The camera preview and trial results appear in the same window. Set **Camera index** to `1` to use OpenCV camera index 1 (the default); camera indices are zero-based, so change it to `0` if needed for your device.

To use the camera to control the doorbell light, upload `Hardware/DoorBell/DoorBell.ino` to the Arduino and connect it over USB. Select **Low-light doorbell**, enter the Arduino's serial port (for example, `COM3`), and use baud rate `115200`. Set the camera index and a mean grayscale brightness threshold from 0 to 255. The GUI sends `ON` when the camera frame's mean brightness is below the threshold and `OFF` otherwise; the sketch applies those commands to LED4 on pin 4. Press **Stop monitoring** to stop the camera and switch the LED off. Close other programs using the camera or serial port before starting.

For debugging, the console version can still be run from the `scripts` directory:

```powershell
cd scripts
..\.venv\Scripts\python.exe experiment_mode.py
```

Use a unique study ID such as `baseline-2026-11-04`. The program offers three modes:

- Accuracy grid: repeats every key × light condition × distance combination.
- Environmental stress: runs a paired `before` and `after` phase for the same keys.
- Security/replay: repeats genuine, phone, print, wrong-key, and blank inputs.

Each mode asks only for the dimensions relevant to that experiment. Use three replicates for accuracy and stress cells, and ten for security inputs when time allows.

For accuracy, enter light labels such as `low,medium,bright` and distances such as `20,40,60`. The exact values are stored in every row, so the analysis can group by key, light, distance, and replicate.

For environmental stress, the program automatically creates a `before` phase and an `after` phase. Test the same physical key at the same setup in both phases. Record incubator exposure duration separately in the study notes.

For security, `phone-screen`, `paper-print`, `wrong-key`, and `blank` are impostor inputs when the protected expected pattern is selected. The final decision is recorded for every trial.

The optional LED mode can be `off`, `on`, or `auto`. In `auto`, the program logs the mean camera brightness and requests the LED when brightness falls below the configured threshold. To physically drive an LED, set the serial port and use a controller that accepts `ON` and `OFF` newline commands. If no port is supplied, the request is still logged but no hardware is switched.

In the CSV, `mean_best_match_score` and `mean_expected_match_score` summarize candidate-detection frames. The decisive fields are `decision` and `unlock_event`; use those for acceptance, FAR, and FRR rather than frame counts.

Press Enter only when the operator and input are ready. Do not move the input during a trial. The program records `ACCEPT` only when the selected pattern remains detected for the configured two-second unlock delay. Otherwise it records `REJECT`.

## 4. Run environmental stress tests

Record the incubator temperature and exposure duration in the study notes. After stress exposure, allow the tag to reach the defined test temperature, then run the same number of trials with the same camera setup.

Use condition labels such as `incubator-30C` or `incubator-50C` and enter the temperature. Do not compare different temperatures or different keys as if they were a paired before/after result.

## 5. Run replay/security tests

For a phone test, use `phone-screen` as the input type. For a paper test, use `paper-print`. Use the same key image, display size or print size, distance, lighting, and number of trials as the genuine baseline.

For false-accept testing, set the expected pattern to the protected key while presenting a different physical key, phone replay, paper replay, or blank scene. These are impostor trials. The `ACCEPT` count from these trials is used for FAR.

## 6. Export and review

The main files are:

- `data/registration_log.csv`: registration captures
- `data/experiment_attempts.csv`: one row per authentication trial, including key, light, distance, phase, input type, LED state, scores, latency, and decision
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
