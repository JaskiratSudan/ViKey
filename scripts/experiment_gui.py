"""No-console Tkinter front end for ViKey experiment_mode."""

import queue
import threading
import tkinter as tk
from tkinter import ttk
from pathlib import Path

import cv2
from PIL import Image, ImageTk

import experiment_mode as engine


class ExperimentGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("ViKey Experiment Console")
        self.root.geometry("1040x760")
        self.root.minsize(900, 650)
        self.fields = {}
        self.running = False
        self.stop_event = threading.Event()
        self.next_event = threading.Event()
        self.log_queue = queue.Queue()
        self.preview_queue = queue.Queue(maxsize=2)
        self.config_values = {}
        self.mode_name = ""
        self._build()
        self.root.after(100, self._poll)

    def _build(self):
        outer = ttk.Frame(self.root, padding=14)
        outer.pack(fill="both", expand=True)
        ttk.Label(outer, text="ViKey Experiment Console", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(outer, text="Choose a protocol, enter the test dimensions, and run repeatable trials.").pack(anchor="w", pady=(2, 12))

        top = ttk.Frame(outer)
        top.pack(fill="x")
        self._field(top, "Study ID", "vikey-study-01", 0, 0)
        ttk.Label(top, text="Experiment").grid(row=0, column=2, sticky="w", padx=(18, 6))
        self.mode = ttk.Combobox(top, values=["Accuracy grid", "Environmental stress", "Security / replay", "Low-light doorbell"], state="readonly", width=25)
        self.mode.current(0)
        self.mode.grid(row=0, column=3, sticky="w")
        self.mode.bind("<<ComboboxSelected>>", lambda _: self._show_mode())

        self.mode_frame = ttk.Frame(outer)
        self.mode_frame.pack(fill="x", pady=12)
        self._show_mode()

        controls = ttk.Frame(outer)
        controls.pack(fill="x", pady=(0, 10))
        self.start_button = ttk.Button(controls, text="Start experiment", command=self.start)
        self.start_button.pack(side="left")
        self.stop_button = ttk.Button(controls, text="Stop after current trial", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=8)
        self.next_button = ttk.Button(controls, text="Start next trial", command=self.start_next, state="disabled")
        self.next_button.pack(side="left")
        self.status = ttk.Label(controls, text="Ready")
        self.status.pack(side="left", padx=14)

        body = ttk.Panedwindow(outer, orient="horizontal")
        body.pack(fill="both", expand=True)
        preview_frame = ttk.Labelframe(body, text="Camera preview", padding=6)
        log_frame = ttk.Labelframe(body, text="Trial log", padding=6)
        body.add(preview_frame, weight=3)
        body.add(log_frame, weight=2)
        self.preview = ttk.Label(preview_frame, text="Preview appears during a trial")
        self.preview.pack(fill="both", expand=True)
        self.log = tk.Text(log_frame, height=20, width=42, state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True)

    def _field(self, parent, label, default, row, column, width=24):
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", padx=(0 if column == 0 else 18, 6), pady=3)
        entry = ttk.Entry(parent, width=width)
        entry.insert(0, default)
        entry.grid(row=row, column=column + 1, sticky="w", pady=3)
        self.fields[label] = entry
        return entry

    def _clear_mode(self):
        for child in self.mode_frame.winfo_children():
            child.destroy()
        self.fields = {key: value for key, value in self.fields.items() if key == "Study ID"}

    def _combo_field(self, parent, label, values, default, row, column):
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", padx=(0 if column == 0 else 18, 6), pady=3)
        combo = ttk.Combobox(parent, values=values, state="readonly", width=21)
        combo.set(default)
        combo.grid(row=row, column=column + 1, sticky="w", pady=3)
        self.fields[label] = combo
        return combo

    def _show_mode(self):
        self._clear_mode()
        frame = self.mode_frame
        mode = self.mode.get()
        if mode == "Low-light doorbell":
            self._field(frame, "Low-light threshold (0-255)", "45", 0, 0, 10)
            self._field(frame, "LED serial port", "", 1, 0, 25)
            self._field(frame, "LED baud", "115200", 1, 2, 10)
            self._field(frame, "Camera index", "1", 2, 0, 10)
            return
        if mode in {"Accuracy grid", "Environmental stress"}:
            self._field(frame, "Pattern IDs", "10,11,13,15,16,18", 0, 0, 30)
        if mode == "Accuracy grid":
            self._field(frame, "Light conditions", "low,medium,bright", 0, 2, 25)
            self._field(frame, "Distances (cm)", "20,40,60", 1, 0, 30)
            self._field(frame, "Replicates", "3", 1, 2, 10)
            self._field(frame, "Seconds/trial", "5", 2, 0, 10)
            self._combo_field(frame, "LED mode", ["off", "on", "auto"], "auto", 2, 2)
            self._field(frame, "LED light conditions", "low", 3, 0, 30)
            ttk.Label(frame, text="Blank LED condition means LED off; use all to enable it for every light condition.").grid(row=3, column=2, columnspan=2, sticky="w", padx=(18, 6))
        elif mode == "Environmental stress":
            self._field(frame, "Stress temperature (C)", "50", 0, 2, 10)
            self._field(frame, "Replicates/phase", "3", 1, 0, 10)
            self._field(frame, "Seconds/trial", "5", 1, 2, 10)
            self._combo_field(frame, "LED mode", ["off", "on", "auto"], "auto", 2, 0)
            ttk.Label(frame, text="The same keys are run before and after stress.").grid(row=2, column=2, columnspan=2, sticky="w", padx=(18, 6))
        else:
            self._field(frame, "Protected pattern", "18", 0, 2, 10)
            self._field(frame, "Input types", "genuine,phone-screen,paper-print,wrong-key,blank", 1, 0, 55)
            self._field(frame, "Replicates/input", "10", 2, 0, 10)
            self._field(frame, "Seconds/trial", "5", 2, 2, 10)
            self._combo_field(frame, "LED mode", ["off", "on", "auto"], "auto", 3, 0)
        self._field(frame, "LED serial port", "", 4, 0, 25)
        self._field(frame, "LED baud", "115200", 4, 2, 10)
        self._field(frame, "Camera index", "1", 5, 0, 10)

    def value(self, label):
        if self.config_values:
            return self.config_values.get(label, "").strip()
        return self.fields[label].get().strip()

    def values(self, label):
        return [item.strip() for item in self.value(label).split(",") if item.strip()]

    def report(self, text):
        self.log_queue.put(str(text))

    def start(self):
        if self.running:
            return
        self.running = True
        self.stop_event.clear()
        self.next_event.clear()
        self.config_values = {label: widget.get() for label, widget in self.fields.items()}
        self.mode_name = self.mode.get()
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        if self.mode_name == "Low-light doorbell":
            self.stop_button.configure(text="Stop monitoring")
            self.status.configure(text="Starting low-light monitor...")
        else:
            self.stop_button.configure(text="Stop after current trial")
            self.status.configure(text="Loading templates...")
        threading.Thread(target=self._worker, daemon=True).start()

    def stop(self):
        self.stop_event.set()
        self.next_event.set()
        self.report("Stop requested; current trial will finish its frame loop.")

    def start_next(self):
        if self.running:
            self.next_event.set()
            self.next_button.configure(state="disabled")

    def _worker(self):
        led = None
        try:
            mode = self.mode_name
            if mode == "Low-light doorbell":
                port = self.value("LED serial port")
                if not port:
                    raise ValueError("Enter the Arduino serial port (for example, COM3).")
                baud = int(self.value("LED baud") or "115200")
                threshold = float(self.value("Low-light threshold (0-255)"))
                if not 0 <= threshold <= 255:
                    raise ValueError("Low-light threshold must be between 0 and 255.")
                led = engine.LEDController(port, baud, required=True)
                self.report(f"Monitoring camera brightness; LED turns on below {threshold:g}.")
                engine.run_low_light_monitor(
                    camera_index=int(self.value("Camera index") or "1"),
                    threshold=threshold,
                    led_controller=led,
                    stop_event=self.stop_event,
                    preview_queue=self.preview_queue,
                    report=self.report,
                )
                self.report("Low-light monitor stopped.")
                return

            original_map, templates = engine.load_templates()
            if not templates:
                raise RuntimeError(f"No templates found in {engine.TEMPLATE_DIR}")
            study = self.value("Study ID") or "vikey-study-01"
            port = self.value("LED serial port")
            baud = int(self.value("LED baud") or "115200")
            led_mode = self.value("LED mode")
            led = engine.LEDController(port, baud) if led_mode in {"on", "auto"} else engine.LEDController()
            selected_keys = self.values("Pattern IDs")
            if mode == "Security / replay":
                selected_keys = [self.value("Protected pattern")]
            missing = [key for key in selected_keys if key not in original_map]
            if missing:
                raise ValueError(f"Unavailable pattern ID(s): {', '.join(missing)}")
            self.report(f"Started {mode} | study={study}")
            if mode == "Accuracy grid":
                self._accuracy(study, original_map, templates, led, led_mode)
            elif mode == "Environmental stress":
                self._stress(study, original_map, templates, led, led_mode)
            else:
                self._security(study, original_map, templates, led, led_mode)
            self.report("Experiment complete. Results are in data/experiment_attempts.csv.")
        except Exception as exc:
            self.report(f"ERROR: {exc}")
        finally:
            try:
                if led is not None:
                    led.close()
            except Exception as exc:
                self.report(f"ERROR: could not close LED connection: {exc}")
            finally:
                self.log_queue.put("__DONE__")

    def _trial(self, *args, **kwargs):
        trial_id = args[6]
        self.next_event.clear()
        self.log_queue.put("__READY__" + trial_id)
        while not self.stop_event.is_set() and not self.next_event.wait(0.1):
            pass
        if self.stop_event.is_set():
            return None
        kwargs.update(
            camera_index=int(self.value("Camera index") or "1"),
            stop_event=self.stop_event,
            preview_queue=self.preview_queue,
            report=self.report,
        )
        return engine.run_trial(*args, **kwargs)

    def _accuracy(self, study, original_map, templates, led, led_mode):
        lights = self.values("Light conditions")
        led_lights = set(self.values("LED light conditions"))
        for key in self.values("Pattern IDs"):
            for light in lights:
                for distance in self.values("Distances (cm)"):
                    trial_led_mode = led_mode if "all" in led_lights or light in led_lights else "off"
                    for replicate in range(1, int(self.value("Replicates") or "3") + 1):
                        if self.stop_event.is_set(): return
                        trial = f"{study}-accuracy-{key}-{light}-{distance}-{replicate:02d}"
                        self.report(f"Ready: {trial}. Present the tag, then click Start next trial is not required; beginning automatically.")
                        self._trial(key, f"accuracy-{light}-{distance}cm", "genuine", "", float(self.value("Seconds/trial") or "5"), study, trial, original_map, templates, mode="accuracy", light_condition=light, distance_cm=distance, replicate=replicate, led_mode=trial_led_mode, led_controller=led)

    def _stress(self, study, original_map, templates, led, led_mode):
        temp = self.value("Stress temperature (C)")
        for phase, condition, trial_temp in (("before", "original", ""), ("after", f"incubator-{temp}C", temp)):
            for key in self.values("Pattern IDs"):
                for replicate in range(1, int(self.value("Replicates/phase") or "3") + 1):
                    if self.stop_event.is_set(): return
                    trial = f"{study}-stress-{phase}-{key}-{replicate:02d}"
                    self._trial(key, condition, "genuine", trial_temp, float(self.value("Seconds/trial") or "5"), study, trial, original_map, templates, mode="environmental", phase=phase, replicate=replicate, led_mode=led_mode, led_controller=led)

    def _security(self, study, original_map, templates, led, led_mode):
        key = self.value("Protected pattern")
        for input_type in self.values("Input types"):
            for replicate in range(1, int(self.value("Replicates/input") or "10") + 1):
                if self.stop_event.is_set(): return
                trial = f"{study}-security-{input_type}-{replicate:02d}"
                self._trial(key, f"security-{input_type}", input_type, "", float(self.value("Seconds/trial") or "5"), study, trial, original_map, templates, mode="security", replicate=replicate, led_mode=led_mode, led_controller=led)

    def _poll(self):
        while True:
            try:
                message = self.log_queue.get_nowait()
            except queue.Empty:
                break
            if message == "__DONE__":
                self.running = False
                self.start_button.configure(state="normal")
                self.stop_button.configure(state="disabled")
                self.stop_button.configure(text="Stop after current trial")
                self.next_button.configure(state="disabled")
                self.status.configure(text="Ready")
            elif message.startswith("__READY__"):
                self.next_button.configure(state="normal")
                self.status.configure(text="Ready: " + message[len("__READY__"):])
            else:
                self.log.configure(state="normal")
                self.log.insert("end", message + "\n")
                self.log.see("end")
                self.log.configure(state="disabled")
        latest = None
        try:
            while True:
                latest = self.preview_queue.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            image = cv2.cvtColor(latest, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)
            image.thumbnail((650, 520))
            self.preview_image = ImageTk.PhotoImage(image)
            self.preview.configure(image=self.preview_image, text="")
        self.root.after(100, self._poll)


if __name__ == "__main__":
    app = tk.Tk()
    ExperimentGUI(app)
    app.mainloop()
