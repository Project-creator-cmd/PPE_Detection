# =============================================================================
#  app.py  —  PPE Violation Detection  |  Industry-Ready Desktop UI
# =============================================================================
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading, time, os, queue
from collections import defaultdict
from PIL import Image, ImageTk
import cv2, torch

from ppe_violation_tracker import (
    PPEViolationTracker, PPE_PAIRS, generate_summary_report
)

# ── Design tokens ─────────────────────────────────────────────────────────────
BG      = "#0d1117"
PANEL   = "#161b22"
CARD    = "#21262d"
BORDER  = "#30363d"
GREEN   = "#2ea043"
RED     = "#da3633"
YELLOW  = "#d29922"
CYAN    = "#58a6ff"
TEXT    = "#e6edf3"
MUTED   = "#8b949e"
ORANGE  = "#f0883e"

FH = ("Segoe UI", 14, "bold")   # header
FN = ("Segoe UI", 10)           # normal
FS = ("Segoe UI",  9)           # small
FM = ("Consolas",  9)           # monospace log

# ── Helpers ───────────────────────────────────────────────────────────────────

def _lighten(h, amt=30):
    h = h.lstrip("#")
    r, g, b = (min(255, int(h[i:i+2], 16) + amt) for i in (0, 2, 4))
    return f"#{r:02x}{g:02x}{b:02x}"

def flat_btn(parent, text, bg, cmd, state="normal"):
    b = tk.Button(parent, text=text, font=FS, bg=bg, fg=TEXT,
                  relief="flat", bd=0, activebackground=_lighten(bg),
                  activeforeground=TEXT, padx=12, pady=6,
                  cursor="hand2", state=state, command=cmd)
    b.bind("<Enter>", lambda e: b.config(bg=_lighten(bg)))
    b.bind("<Leave>", lambda e: b.config(bg=bg))
    return b

def lbl(parent, text, font=FN, fg=TEXT, bg=BG, **kw):
    return tk.Label(parent, text=text, font=font, fg=fg, bg=bg, **kw)

def divider(parent):
    return tk.Frame(parent, bg=BORDER, height=1)

def stat_row(parent, label_text, var, val_color=TEXT):
    """One row in the stats panel: label left, value right."""
    row = tk.Frame(parent, bg=CARD)
    row.pack(fill="x", padx=12, pady=3)
    lbl(row, label_text, font=FS, fg=MUTED, bg=CARD).pack(side="left")
    tk.Label(row, textvariable=var, font=("Segoe UI", 12, "bold"),
             fg=val_color, bg=CARD).pack(side="right")
    return row

# =============================================================================
#  Main window
# =============================================================================

class PPEApp(tk.Tk):
    # ── Init ──────────────────────────────────────────────────────────────────
    def __init__(self):
        super().__init__()
        self.title("PPE Violation Detection System")
        self.geometry("1400x840")
        self.minsize(1100, 700)
        self.configure(bg=BG)
        self.resizable(True, True)

        # Runtime state
        self._video_path = ""
        self._running    = False
        self._paused     = False
        self._stop_ev    = threading.Event()
        self._thread     = None
        self._photo      = None          # PhotoImage reference (prevent GC)
        self._frame_q    = queue.Queue(maxsize=2)   # frame pipeline

        # StringVars for live stats
        self._sv = {k: tk.StringVar(value="—")
                    for k in ("persons","violations","compliant",
                              "frames","fps","rate")}
        self._ppe_sv = {n: tk.StringVar(value="0") for n in PPE_PAIRS}

        self._build_ui()
        self._poll_frame_queue()          # start frame-display loop
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self):
        self._build_header()
        divider(self).pack(fill="x")
        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=10, pady=8)
        self._build_video_panel(body)
        self._build_sidebar(body)

    def _build_header(self):
        hdr = tk.Frame(self, bg=PANEL, height=54)
        hdr.pack(fill="x")
        hdr.pack_propagate(False)

        # Logo / title
        lbl(hdr, "  ⛑  PPE Violation Detection System",
            font=FH, fg=CYAN, bg=PANEL).pack(side="left", padx=4, pady=12)

        # Device badge
        dev = "CUDA  (GPU)" if torch.cuda.is_available() else "CPU"
        dev_frame = tk.Frame(hdr, bg=CARD,
                              highlightthickness=1,
                              highlightbackground=BORDER)
        dev_frame.pack(side="right", padx=14, pady=12)
        lbl(dev_frame, f"  Device: {dev}  ", font=FS,
            fg=MUTED, bg=CARD).pack()

    def _build_video_panel(self, parent):
        left = tk.Frame(parent, bg=BG)
        left.pack(side="left", fill="both", expand=True)

        # Canvas
        cv_wrap = tk.Frame(left, bg=CARD,
                            highlightthickness=1, highlightbackground=BORDER)
        cv_wrap.pack(fill="both", expand=True)

        self._canvas = tk.Canvas(cv_wrap, bg="#000000",
                                  highlightthickness=0, cursor="crosshair")
        self._canvas.pack(fill="both", expand=True)
        self._canvas.bind("<Configure>", self._on_canvas_resize)

        self._placeholder = self._canvas.create_text(
            640, 360,
            text="Browse a video file, then press  Start",
            font=("Segoe UI", 15), fill=MUTED, anchor="center")

        # Progress bar
        sty = ttk.Style()
        sty.theme_use("clam")
        sty.configure("PPE.Horizontal.TProgressbar",
                       troughcolor=CARD, background=CYAN,
                       bordercolor=BORDER, lightcolor=CYAN, darkcolor=CYAN)
        self._pbar = ttk.Progressbar(left, style="PPE.Horizontal.TProgressbar",
                                      mode="determinate", maximum=100, value=0)
        self._pbar.pack(fill="x", pady=(4, 0))

        self._status_lbl = lbl(left, "Ready.", font=FS, fg=MUTED, bg=BG)
        self._status_lbl.pack(anchor="w", pady=(2, 0))

        # Control bar
        self._build_controls(left)

    def _build_controls(self, parent):
        bar = tk.Frame(parent, bg=PANEL,
                       highlightthickness=1, highlightbackground=BORDER)
        bar.pack(fill="x", pady=(6, 0))

        # Row 1 — file picker
        row1 = tk.Frame(bar, bg=PANEL)
        row1.pack(fill="x", padx=10, pady=(8, 2))

        flat_btn(row1, "  Browse Video", CARD, self._browse).pack(side="left")

        self._file_lbl = lbl(row1, "No file selected",
                              font=FS, fg=MUTED, bg=PANEL)
        self._file_lbl.pack(side="left", padx=10)

        # Row 2 — action buttons
        row2 = tk.Frame(bar, bg=PANEL)
        row2.pack(fill="x", padx=10, pady=(2, 8))

        self._b_start  = flat_btn(row2, "  ▶  Start",   GREEN,  self._start)
        self._b_pause  = flat_btn(row2, "  ⏸  Pause",   YELLOW, self._toggle_pause, state="disabled")
        self._b_stop   = flat_btn(row2, "  ⏹  Stop",    RED,    self._stop,         state="disabled")

        divider_v = tk.Frame(row2, bg=BORDER, width=1)

        self._b_report = flat_btn(row2, "  Report",      CARD, self._open_report)
        self._b_csv    = flat_btn(row2, "  CSV Log",     CARD, self._open_csv)
        self._b_shots  = flat_btn(row2, "  Screenshots", CARD, self._open_shots)

        for w in (self._b_start, self._b_pause, self._b_stop,
                  divider_v,
                  self._b_report, self._b_csv, self._b_shots):
            w.pack(side="left", padx=3)

    def _build_sidebar(self, parent):
        side = tk.Frame(parent, bg=BG, width=300)
        side.pack(side="right", fill="y", padx=(10, 0))
        side.pack_propagate(False)

        # ── Live stats ────────────────────────────────────────────────────────
        lbl(side, "LIVE STATISTICS", font=("Segoe UI", 8, "bold"),
            fg=MUTED, bg=BG).pack(anchor="w", pady=(0, 4))

        sc = tk.Frame(side, bg=CARD,
                      highlightthickness=1, highlightbackground=BORDER)
        sc.pack(fill="x")
        tk.Frame(sc, bg=CARD, height=6).pack()   # top padding

        stat_row(sc, "Persons Detected",  self._sv["persons"],    TEXT)
        stat_row(sc, "Active Violations", self._sv["violations"],  RED)
        stat_row(sc, "Compliant",         self._sv["compliant"],   GREEN)
        stat_row(sc, "Frames Processed",  self._sv["frames"],      TEXT)
        stat_row(sc, "FPS",               self._sv["fps"],         CYAN)
        stat_row(sc, "Compliance Rate",   self._sv["rate"],        ORANGE)

        tk.Frame(sc, bg=CARD, height=6).pack()   # bottom padding

        # ── PPE breakdown ─────────────────────────────────────────────────────
        lbl(side, "PPE VIOLATION COUNTS", font=("Segoe UI", 8, "bold"),
            fg=MUTED, bg=BG).pack(anchor="w", pady=(12, 4))

        pc = tk.Frame(side, bg=CARD,
                      highlightthickness=1, highlightbackground=BORDER)
        pc.pack(fill="x")
        tk.Frame(pc, bg=CARD, height=6).pack()

        for name in PPE_PAIRS:
            row = tk.Frame(pc, bg=CARD)
            row.pack(fill="x", padx=12, pady=3)
            # Dot indicator
            tk.Label(row, text="●", font=("Segoe UI", 9),
                     fg=RED, bg=CARD).pack(side="left")
            lbl(row, f"  No {name}", font=FS, fg=TEXT,
                bg=CARD).pack(side="left")
            tk.Label(row, textvariable=self._ppe_sv[name],
                     font=("Segoe UI", 11, "bold"),
                     fg=YELLOW, bg=CARD).pack(side="right")

        tk.Frame(pc, bg=CARD, height=6).pack()

        # ── Alert log ─────────────────────────────────────────────────────────
        lbl(side, "ALERT LOG", font=("Segoe UI", 8, "bold"),
            fg=MUTED, bg=BG).pack(anchor="w", pady=(12, 4))

        log_wrap = tk.Frame(side, bg=CARD,
                             highlightthickness=1, highlightbackground=BORDER)
        log_wrap.pack(fill="both", expand=True)

        sb = tk.Scrollbar(log_wrap, bg=CARD, troughcolor=CARD, relief="flat")
        sb.pack(side="right", fill="y")

        self._log = tk.Text(log_wrap, bg=CARD, fg=TEXT, font=FM,
                             relief="flat", bd=0, wrap="word",
                             state="disabled", yscrollcommand=sb.set,
                             selectbackground=BORDER, padx=8, pady=6)
        self._log.pack(fill="both", expand=True)
        sb.config(command=self._log.yview)

        self._log.tag_config("alert", foreground=RED)
        self._log.tag_config("ok",    foreground=GREEN)
        self._log.tag_config("info",  foreground=MUTED)
        self._log.tag_config("ts",    foreground=YELLOW)

        # Clear log button
        flat_btn(side, "Clear Log", CARD, self._clear_log).pack(
            anchor="e", pady=(4, 0))

    # ── Control handlers ──────────────────────────────────────────────────────

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Select Video File",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv"),
                       ("All files", "*.*")])
        if path:
            self._video_path = path
            short = os.path.basename(path)
            self._file_lbl.config(text=short, fg=TEXT)
            self._log_msg("info", f"Loaded: {short}")

    def _start(self):
        if not self._video_path or not os.path.isfile(self._video_path):
            messagebox.showwarning("No File",
                                   "Please select a valid video file first.")
            return
        if self._running:
            return

        self._reset_stats()
        self._running = True
        self._paused  = False
        self._stop_ev.clear()

        self._b_start.config(state="disabled")
        self._b_pause.config(state="normal")
        self._b_stop.config(state="normal")
        self._pbar.config(mode="indeterminate", value=0)
        self._pbar.start(10)
        self._set_status("Initialising models…")
        self._log_msg("info", "Starting detection pipeline…")

        self._thread = threading.Thread(
            target=self._detection_thread,
            args=(self._video_path,), daemon=True)
        self._thread.start()

    def _toggle_pause(self):
        if not self._running:
            return
        self._paused = not self._paused
        if self._paused:
            self._b_pause.config(text="  ▶  Resume")
            self._set_status("Paused.")
            self._log_msg("info", "Paused.")
        else:
            self._b_pause.config(text="  ⏸  Pause")
            self._set_status("Running…")
            self._log_msg("info", "Resumed.")

    def _stop(self):
        self._stop_ev.set()
        self._running = False
        self._paused  = False
        self._b_start.config(state="normal")
        self._b_pause.config(state="disabled", text="  ⏸  Pause")
        self._b_stop.config(state="disabled")
        self._pbar.stop()
        self._pbar.config(mode="determinate", value=0)
        self._set_status("Stopped.")

    def _open_report(self):
        p = os.path.abspath("ppe_summary_report.png")
        if os.path.isfile(p):
            os.startfile(p)
        else:
            messagebox.showinfo("Not ready",
                                "Process a video first to generate the report.")

    def _open_csv(self):
        p = os.path.abspath("violation_log.csv")
        if os.path.isfile(p):
            os.startfile(p)
        else:
            messagebox.showinfo("Not ready", "No CSV log found yet.")

    def _open_shots(self):
        p = os.path.abspath("violation_screenshots")
        if os.path.isdir(p):
            os.startfile(p)
        else:
            messagebox.showinfo("Not ready", "No screenshots folder yet.")

    def _clear_log(self):
        self._log.config(state="normal")
        self._log.delete("1.0", "end")
        self._log.config(state="disabled")

    # ── Detection thread ──────────────────────────────────────────────────────

    def _detection_thread(self, video_path: str):
        """Runs in background thread. Pushes frames into _frame_q."""
        try:
            tracker = PPEViolationTracker(
                ppe_model_path="ppe.pt",
                person_model_path="yolov8m.pt",
                violation_threshold=5.0,
                confidence=0.35,
            )

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                self.after(0, lambda: messagebox.showerror(
                    "Error", f"Cannot open video:\n{video_path}"))
                self.after(0, self._stop)
                return

            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            vid_fps = cap.get(cv2.CAP_PROP_FPS) or 30
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            writer = cv2.VideoWriter(
                "output_ppe_detected.mp4",
                cv2.VideoWriter_fourcc(*"mp4v"),
                vid_fps, (W, H))

            # Switch progress bar to determinate
            self.after(0, lambda: self._pbar.stop())
            self.after(0, lambda: self._pbar.config(
                mode="determinate", maximum=max(total_f, 1), value=0))
            self.after(0, lambda: self._log_msg(
                "ok",
                f"Video: {os.path.basename(video_path)}  "
                f"({total_f} frames @ {vid_fps:.0f} fps)"))

            fn          = 0
            t0          = time.time()
            fc          = 0
            fps_disp    = 0.0
            last_alert  = defaultdict(float)
            ppe_miss    = defaultdict(int)

            while not self._stop_ev.is_set():
                if self._paused:
                    time.sleep(0.05)
                    continue

                ret, frame = cap.read()
                if not ret:
                    break

                fn += 1;  fc += 1
                now = time.time()
                if now - t0 >= 0.5:
                    fps_disp = round(fc / (now - t0), 1)
                    fc = 0;  t0 = now

                tracker._fps_display = fps_disp
                out_frame, vstatus, _ = tracker.process_frame(frame, fn)
                writer.write(out_frame)

                # Stats
                active_v  = sum(1 for v in vstatus.values() if v)
                compliant = len(vstatus) - active_v
                for wid, is_v in vstatus.items():
                    if is_v:
                        info  = tracker._tracks[wid]
                        items = info.get("missing", [])
                        for it in items:
                            ppe_miss[it] += 1
                        if now - last_alert[wid] >= 4.0:
                            dur = info.get("duration", 0.0)
                            msg = (f"Worker {wid} — missing: "
                                   f"{', '.join(items)}  ({dur:.1f}s)")
                            self.after(0, lambda m=msg:
                                       self._log_msg("alert", m))
                            last_alert[wid] = now

                rate = 0.0 if fn == 0 else \
                    max(0, (fn - tracker.total_viol_frames) / fn * 100)

                # Push frame to display queue (non-blocking, drop if full)
                try:
                    self._frame_q.put_nowait(out_frame.copy())
                except queue.Full:
                    pass

                # Update stats (throttled to every 5 frames)
                if fn % 5 == 0:
                    self.after(0, lambda f=fps_disp, n=fn,
                                          av=active_v, cp=compliant,
                                          tp=len(vstatus), rt=rate,
                                          pm=dict(ppe_miss):
                               self._update_stats(f, n, av, cp, tp, rt, pm))
                    if total_f > 0:
                        self.after(0, lambda n=fn, t=total_f:
                                   self._pbar.config(value=n))
                        self.after(0, lambda n=fn, t=total_f:
                                   self._set_status(
                                       f"Processing frame {n} / {t}  "
                                       f"({n/t*100:.0f}%)"))

            cap.release()
            writer.release()

            # Final report
            if tracker._sec_bucket:
                lo, hi = min(tracker._sec_bucket), max(tracker._sec_bucket)
                tracker.viol_per_sec = [
                    tracker._sec_bucket.get(s, 0) for s in range(lo, hi+1)]

            generate_summary_report(
                dict(tracker.miss_counts), tracker.viol_per_sec,
                tracker.total_frames, tracker.total_viol_frames)

            rate_f = 0.0 if tracker.total_frames == 0 else \
                max(0, (tracker.total_frames - tracker.total_viol_frames) /
                    tracker.total_frames * 100)

            self.after(0, lambda: self._log_msg(
                "ok",
                f"Complete — {tracker.total_frames} frames | "
                f"{tracker.total_viol_frames} violation frames | "
                f"Compliance: {rate_f:.1f}%"))
            self.after(0, lambda r=rate_f:
                       self._set_status(
                           f"Done.  Compliance rate: {r:.1f}%  "
                           f"— output_ppe_detected.mp4 saved."))
            self.after(0, lambda: self._pbar.config(
                value=total_f if total_f > 0 else 100))

        except Exception as e:
            self.after(0, lambda: messagebox.showerror("Runtime Error", str(e)))
        finally:
            self.after(0, self._stop)

    # ── Frame display (polled from main thread) ───────────────────────────────

    def _poll_frame_queue(self):
        """Called every 30 ms from the Tk main loop to display queued frames."""
        try:
            frame = self._frame_q.get_nowait()
            self._display_frame(frame)
        except queue.Empty:
            pass
        self.after(30, self._poll_frame_queue)

    def _display_frame(self, frame: "np.ndarray"):
        try:
            rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img   = Image.fromarray(rgb)
            cw    = self._canvas.winfo_width()
            ch    = self._canvas.winfo_height()
            if cw > 4 and ch > 4:
                img.thumbnail((cw, ch), Image.LANCZOS)
            photo = ImageTk.PhotoImage(image=img)
            self._photo = photo   # prevent GC
            self._canvas.delete("all")
            self._canvas.create_image(cw//2, ch//2,
                                       anchor="center", image=photo)
        except Exception:
            pass

    def _on_canvas_resize(self, event):
        if not self._running:
            self._canvas.coords(self._placeholder,
                                 event.width//2, event.height//2)

    # ── Stats / status helpers ────────────────────────────────────────────────

    def _update_stats(self, fps, frames, violations, compliant,
                       persons, rate, ppe_miss):
        self._sv["fps"].set(str(fps))
        self._sv["frames"].set(str(frames))
        self._sv["violations"].set(str(violations))
        self._sv["compliant"].set(str(compliant))
        self._sv["persons"].set(str(persons))
        self._sv["rate"].set(f"{rate:.1f}%")
        for name, var in self._ppe_sv.items():
            var.set(str(ppe_miss.get(name, 0)))

    def _reset_stats(self):
        for v in self._sv.values():
            v.set("—")
        for v in self._ppe_sv.values():
            v.set("0")

    def _set_status(self, msg: str):
        self._status_lbl.config(text=msg)

    def _log_msg(self, tag: str, msg: str):
        ts = time.strftime("%H:%M:%S")
        self._log.config(state="normal")
        self._log.insert("end", f"[{ts}]  ", "ts")
        self._log.insert("end", msg + "\n", tag)
        self._log.see("end")
        self._log.config(state="disabled")

    # ── Close ─────────────────────────────────────────────────────────────────

    def _on_close(self):
        self._stop_ev.set()
        self._running = False
        self.destroy()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = PPEApp()
    app.mainloop()
