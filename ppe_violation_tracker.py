# =============================================================================
#  ppe_violation_tracker.py  —  Industry-Ready PPE Detection Engine
#  Model: keremberke/yolov8m-protective-equipment-detection
#  Classes: {0:glove,1:goggles,2:helmet,3:mask,
#            4:no_glove,5:no_goggles,6:no_helmet,7:no_mask,8:no_shoes,9:shoes}
# =============================================================================

import cv2, csv, os, time, datetime, threading
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Optional

# ── PPE class pairs (worn_id → missing_id) ───────────────────────────────────
PPE_PAIRS: Dict[str, Dict[str, int]] = {
    "Helmet":  {"worn": 2, "missing": 6},
    "Gloves":  {"worn": 0, "missing": 4},
    "Goggles": {"worn": 1, "missing": 5},
    "Mask":    {"worn": 3, "missing": 7},
    "Shoes":   {"worn": 9, "missing": 8},
}

# ── Colours (BGR) ─────────────────────────────────────────────────────────────
CLR_GREEN  = (50,  205,  50)
CLR_RED    = (30,   30, 220)
CLR_YELLOW = (0,   200, 255)
CLR_WHITE  = (240, 240, 240)
CLR_CYAN   = (220, 180,   0)
CLR_ORANGE = (30,  140, 255)
CLR_DARK   = (12,  15,  18)
CLR_PANEL  = (20,  25,  32)

FONT  = cv2.FONT_HERSHEY_SIMPLEX
FONTB = cv2.FONT_HERSHEY_DUPLEX

# =============================================================================
#  Low-level drawing primitives
# =============================================================================

def _clamp(v, lo, hi):
    return max(lo, min(hi, v))

def text_bg(img, text, x, y, scale=0.52, color=CLR_WHITE, thickness=1,
            bg=CLR_DARK, alpha=0.72, pad=4):
    """
    Draw text with a semi-transparent filled background.
    Automatically clamps to frame bounds so nothing is drawn off-screen.
    """
    h, w = img.shape[:2]
    (tw, th), bl = cv2.getTextSize(text, FONT, scale, thickness)
    rx1 = _clamp(x - pad,      0, w - 1)
    ry1 = _clamp(y - th - pad, 0, h - 1)
    rx2 = _clamp(x + tw + pad, 0, w - 1)
    ry2 = _clamp(y + bl + pad, 0, h - 1)
    if rx2 <= rx1 or ry2 <= ry1:
        return
    roi = img[ry1:ry2, rx1:rx2]
    overlay = roi.copy()
    cv2.rectangle(overlay, (0, 0), (rx2-rx1, ry2-ry1), bg, -1)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)
    tx = _clamp(x, 0, w - tw - 1)
    ty = _clamp(y, th, h - 1)
    cv2.putText(img, text, (tx, ty), FONT, scale, color, thickness, cv2.LINE_AA)


def filled_rect(img, pt1, pt2, color, alpha=0.55):
    """Semi-transparent filled rectangle."""
    h, w = img.shape[:2]
    x1 = _clamp(pt1[0], 0, w-1);  y1 = _clamp(pt1[1], 0, h-1)
    x2 = _clamp(pt2[0], 0, w-1);  y2 = _clamp(pt2[1], 0, h-1)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    overlay = roi.copy()
    cv2.rectangle(overlay, (0, 0), (x2-x1, y2-y1), color, -1)
    cv2.addWeighted(overlay, alpha, roi, 1 - alpha, 0, roi)


def corner_box(img, x1, y1, x2, y2, color, thick=3, arm=22):
    """Draw corner-bracket style bounding box."""
    h, w = img.shape[:2]
    x1 = _clamp(x1, 0, w-1);  y1 = _clamp(y1, 0, h-1)
    x2 = _clamp(x2, 0, w-1);  y2 = _clamp(y2, 0, h-1)
    # thin full border
    cv2.rectangle(img, (x1, y1), (x2, y2), (*color[:3],), 1)
    # corner arms
    for (ax, ay), (dx, dy) in [
        ((x1,y1),(1,0)),((x1,y1),(0,1)),
        ((x2,y1),(-1,0)),((x2,y1),(0,1)),
        ((x1,y2),(1,0)),((x1,y2),(0,-1)),
        ((x2,y2),(-1,0)),((x2,y2),(0,-1)),
    ]:
        ex = _clamp(ax + dx*arm, 0, w-1)
        ey = _clamp(ay + dy*arm, 0, h-1)
        cv2.line(img, (ax, ay), (ex, ey), color, thick)

# =============================================================================
#  HUD overlays
# =============================================================================

def hud_top_bar(img, fps: float, persons: int, violations: int, compliant: int):
    """Full-width top bar: title | clock | fps  +  counter box."""
    h, w = img.shape[:2]
    BAR = 46
    filled_rect(img, (0, 0), (w, BAR), CLR_DARK, 0.82)
    cv2.line(img, (0, BAR), (w, BAR), (45, 50, 58), 1)

    # Title
    cv2.putText(img, "PPE DETECTION SYSTEM", (12, 30),
                FONTB, 0.65, CLR_CYAN, 1, cv2.LINE_AA)

    # Clock (centre)
    dt = datetime.datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
    (tw, _), _ = cv2.getTextSize(dt, FONT, 0.52, 1)
    cv2.putText(img, dt, (w//2 - tw//2, 28), FONT, 0.52, CLR_WHITE, 1, cv2.LINE_AA)

    # FPS (right)
    fps_s = f"FPS: {fps:.1f}"
    (fw, _), _ = cv2.getTextSize(fps_s, FONTB, 0.58, 1)
    cv2.putText(img, fps_s, (w - fw - 12, 28), FONTB, 0.58, CLR_GREEN, 1, cv2.LINE_AA)

    # Counter box (top-right, below bar)
    bw, bh = 185, 72
    bx1, by1 = w - bw - 6, BAR + 4
    bx2, by2 = w - 6, BAR + 4 + bh
    filled_rect(img, (bx1, by1), (bx2, by2), CLR_PANEL, 0.80)
    cv2.rectangle(img, (bx1, by1), (bx2, by2), (45, 50, 58), 1)
    pad = 8
    cv2.putText(img, f"Persons   : {persons}",    (bx1+pad, by1+20), FONT, 0.44, CLR_WHITE,  1, cv2.LINE_AA)
    cv2.putText(img, f"Violations: {violations}", (bx1+pad, by1+40), FONT, 0.44, CLR_RED,    1, cv2.LINE_AA)
    cv2.putText(img, f"Compliant : {compliant}",  (bx1+pad, by1+60), FONT, 0.44, CLR_GREEN,  1, cv2.LINE_AA)


def hud_checklist(img, ppe_status: Dict[str, bool]):
    """Bottom-left PPE checklist panel."""
    h, w = img.shape[:2]
    ROW, PAD, PW = 20, 6, 178
    PH = ROW * len(ppe_status) + PAD * 2 + 18
    x1, y1 = 6, h - PH - 6
    x2, y2 = x1 + PW, h - 6
    filled_rect(img, (x1, y1), (x2, y2), CLR_PANEL, 0.80)
    cv2.rectangle(img, (x1, y1), (x2, y2), (45, 50, 58), 1)
    cv2.putText(img, "PPE CHECKLIST", (x1+PAD, y1+14),
                FONTB, 0.38, CLR_CYAN, 1, cv2.LINE_AA)
    for i, (name, worn) in enumerate(ppe_status.items()):
        ty  = y1 + 18 + PAD + (i+1)*ROW
        col = CLR_GREEN if worn else CLR_RED
        tag = "OK" if worn else "XX"
        cv2.putText(img, f"[{tag}] {name}", (x1+PAD, ty),
                    FONT, 0.42, col, 1, cv2.LINE_AA)


def hud_violation_flash(img, frame_no: int):
    """Flashing red border + warning banner on violation frames."""
    h, w = img.shape[:2]
    if (frame_no // 12) % 2 == 0:
        cv2.rectangle(img, (0, 0), (w-1, h-1), CLR_RED, 5)
    warn = "!! VIOLATION DETECTED !!"
    (tw, th), _ = cv2.getTextSize(warn, FONTB, 0.85, 2)
    tx, ty = w//2 - tw//2, 88
    filled_rect(img, (tx-10, ty-th-6), (tx+tw+10, ty+8), (0,0,0), 0.68)
    cv2.putText(img, warn, (tx, ty), FONTB, 0.85, CLR_RED, 2, cv2.LINE_AA)


def hud_danger_zone(img, polygon: Optional[np.ndarray]):
    """Draw optional danger zone polygon."""
    if polygon is None or len(polygon) < 3:
        return
    overlay = img.copy()
    cv2.fillPoly(overlay, [polygon], (0, 200, 255))
    cv2.addWeighted(overlay, 0.10, img, 0.90, 0, img)
    cv2.polylines(img, [polygon], True, CLR_YELLOW, 2)
    cx = int(polygon[:, 0].mean())
    cy = int(polygon[:, 1].min()) - 10
    text_bg(img, "PPE ZONE", cx-36, cy, scale=0.50,
            color=CLR_YELLOW, bg=(0, 70, 70))

# =============================================================================
#  CSV logger  (deduplicates within the same second per person)
# =============================================================================

class ViolationCSVLogger:
    PATH    = "violation_log.csv"
    HEADERS = ["Timestamp", "Frame_Number", "Person_ID", "Missing_Equipment"]

    def __init__(self):
        self._seen: Dict[int, str] = {}
        with open(self.PATH, "w", newline="") as f:
            csv.writer(f).writerow(self.HEADERS)

    def log(self, frame_no: int, pid: int, missing: List[str]):
        if not missing:
            return
        ts  = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        key = f"{pid}_{ts}"
        if self._seen.get(pid) == key:
            return
        self._seen[pid] = key
        with open(self.PATH, "a", newline="") as f:
            csv.writer(f).writerow([ts, frame_no, pid, " | ".join(missing)])


# =============================================================================
#  Screenshot saver  (max 1 per person per 3 s)
# =============================================================================

class ScreenshotSaver:
    FOLDER = "violation_screenshots"

    def __init__(self):
        os.makedirs(self.FOLDER, exist_ok=True)
        self._last: Dict[int, float] = {}

    def save(self, img: np.ndarray, box, pid: int):
        now = time.time()
        if now - self._last.get(pid, 0) < 3.0:
            return
        self._last[pid] = now
        x, y, w, h = box
        x1 = max(0, int(x - w/2));  y1 = max(0, int(y - h/2))
        x2 = min(img.shape[1], int(x + w/2))
        y2 = min(img.shape[0], int(y + h/2))
        crop = img[y1:y2, x1:x2]
        if crop.size == 0:
            return
        ts   = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        path = os.path.join(self.FOLDER, f"violation_{ts}_person{pid}.jpg")
        cv2.imwrite(path, crop)


# =============================================================================
#  Summary report
# =============================================================================

def generate_summary_report(miss_counts: Dict[str, int],
                             viol_per_sec: List[int],
                             total_frames: int,
                             total_violations: int,
                             out: str = "ppe_summary_report.png") -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor("#0d1117")

    # Bar chart
    ax1.set_facecolor("#161b22")
    names  = list(miss_counts.keys()) or list(PPE_PAIRS.keys())
    counts = [miss_counts.get(n, 0) for n in names]
    cols   = ["#da3633" if c > 0 else "#238636" for c in counts]
    bars   = ax1.bar(names, counts, color=cols, edgecolor="#30363d", width=0.55)
    ax1.set_title("Missing PPE Frequency", color="white", fontsize=13, pad=10)
    ax1.set_xlabel("PPE Item",    color="#8b949e", fontsize=10)
    ax1.set_ylabel("Occurrences", color="#8b949e", fontsize=10)
    ax1.tick_params(colors="#8b949e")
    for sp in ax1.spines.values():
        sp.set_edgecolor("#30363d")
    for bar, c in zip(bars, counts):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 str(c), ha="center", color="white", fontsize=10)

    # Line chart
    ax2.set_facecolor("#161b22")
    if viol_per_sec:
        xs = list(range(len(viol_per_sec)))
        ax2.plot(xs, viol_per_sec, color="#da3633", lw=1.8, label="Violations/sec")
        ax2.fill_between(xs, viol_per_sec, alpha=0.18, color="#da3633")
    ax2.set_title("Violations Over Time", color="white", fontsize=13, pad=10)
    ax2.set_xlabel("Second",     color="#8b949e", fontsize=10)
    ax2.set_ylabel("Violations", color="#8b949e", fontsize=10)
    ax2.tick_params(colors="#8b949e")
    for sp in ax2.spines.values():
        sp.set_edgecolor("#30363d")
    ax2.legend(facecolor="#21262d", edgecolor="#30363d", labelcolor="white")

    rate = 0.0 if total_frames == 0 else \
        max(0, (total_frames - total_violations) / total_frames * 100)
    summary = (f"Total Frames: {total_frames}   |   "
               f"Total Violations: {total_violations}   |   "
               f"Compliance Rate: {rate:.1f}%")
    fig.text(0.5, 0.01, summary, ha="center", color="#e6edf3", fontsize=11,
             bbox=dict(facecolor="#21262d", edgecolor="#30363d",
                       boxstyle="round,pad=0.4"))

    plt.tight_layout(rect=[0, 0.07, 1, 1])
    plt.savefig(out, dpi=120, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    return out

# =============================================================================
#  Core tracker
# =============================================================================

class PPEViolationTracker:
    """
    Two-model pipeline:
      1. YOLOv8 person detector + ByteTrack → consistent person IDs
      2. PPE model on each person ROI → detect worn / missing items
    Only items explicitly detected as 'no_*' are flagged as missing.
    Items not detected at all are NOT flagged (avoids false positives on
    small/distant persons where the PPE model has no signal).
    """

    def __init__(self,
                 person_model_path: str = "yolov8m.pt",
                 ppe_model_path:    str = "ppe.pt",
                 violation_threshold: float = 5.0,
                 confidence: float = 0.35,
                 track_history_length: int = 60,
                 danger_zone: Optional[np.ndarray] = None):

        from ultralytics import YOLO
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] Device: {self.device.upper()}")

        self.ppe_model    = YOLO(ppe_model_path).to(self.device)
        self.person_model = YOLO(person_model_path).to(self.device)
        self.conf                = confidence
        self.viol_thresh         = violation_threshold
        self.hist_len            = track_history_length
        self.danger_zone         = danger_zone
        self._fps_display        = 0.0

        # Per-track state
        self._tracks = defaultdict(lambda: {
            "start":    None,
            "duration": 0.0,
            "active":   False,
            "missing":  [],
            "history":  deque(maxlen=track_history_length),
            "last_chg": None,
        })

        # Logging
        self.csv_log    = ViolationCSVLogger()
        self.shots      = ScreenshotSaver()

        # Aggregate stats
        self.total_frames     = 0
        self.total_viol_frames = 0
        self.miss_counts      = defaultdict(int)
        self._sec_bucket: Dict[int, int] = {}
        self.viol_per_sec: List[int]     = []

    # ── PPE check ─────────────────────────────────────────────────────────────

    def _check_ppe(self, box, frame: np.ndarray):
        """
        Run PPE model on person ROI.
        Returns (missing: List[str], detections: List[dict]).
        ONLY flags items where the model explicitly detects a 'no_*' class.
        """
        x, y, w, h = box
        x1 = max(0, int(x - w/2));  y1 = max(0, int(y - h/2))
        x2 = min(frame.shape[1], int(x + w/2))
        y2 = min(frame.shape[0], int(y + h/2))
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0 or roi.shape[0] < 20 or roi.shape[1] < 20:
            return [], []

        res = self.ppe_model(roi, verbose=False, conf=0.30)[0]
        worn, missing_explicit = set(), set()
        dets = []

        if res.boxes is not None:
            for d in res.boxes.data:
                bx1, by1, bx2, by2, conf, cls = d
                cls = int(cls)
                dets.append({
                    "box":  (float(bx1+x1), float(by1+y1),
                             float(bx2+x1), float(by2+y1)),
                    "cls":  cls,
                    "conf": float(conf),
                    "name": res.names[cls],
                })
                for name, ids in PPE_PAIRS.items():
                    if cls == ids["worn"]:
                        worn.add(name)
                    elif cls == ids["missing"]:
                        missing_explicit.add(name)

        # Only flag items the model explicitly called out as missing
        # (not just "not detected" — avoids false positives)
        missing = sorted(missing_explicit - worn)
        return missing, dets

    # ── Violation state machine ────────────────────────────────────────────────

    def _update_track(self, tid: int, missing: List[str],
                       now: float, center: Tuple[float, float]):
        t = self._tracks[tid]
        t["history"].append(center)
        t["missing"] = missing
        has_viol = len(missing) > 0

        if t["last_chg"] is None or now - t["last_chg"] >= 0.5:
            if has_viol:
                if t["start"] is None:
                    t["start"]    = now
                    t["duration"] = 0.0
                else:
                    t["duration"] = now - t["start"]
                t["active"] = t["duration"] >= self.viol_thresh
            else:
                t["start"]    = None
                t["duration"] = 0.0
                t["active"]   = False
            t["last_chg"] = now

        return t["active"], t["duration"]

    # ── Per-person annotation ──────────────────────────────────────────────────

    def _annotate(self, img, box, tid, missing, active, duration, dets):
        fh, fw = img.shape[:2]
        x, y, w, h = box
        x1 = _clamp(int(x - w/2), 0, fw-1)
        y1 = _clamp(int(y - h/2), 0, fh-1)
        x2 = _clamp(int(x + w/2), 0, fw-1)
        y2 = _clamp(int(y + h/2), 0, fh-1)

        color = CLR_RED if (active or missing) else CLR_GREEN
        corner_box(img, x1, y1, x2, y2, color, thick=3)

        # ── Label stack above the box ─────────────────────────────────────────
        # Each label is placed above the previous, starting from y1
        LINE_H = 20
        cursor = y1 - 6   # start just above top edge

        # Line 1: compliance / missing
        if missing:
            miss_str = "  ".join([f"No {m}" for m in missing])
            cursor -= LINE_H
            text_bg(img, miss_str, x1, cursor,
                    scale=0.46, color=CLR_RED, bg=(0,0,0), alpha=0.72)
        else:
            cursor -= LINE_H
            text_bg(img, "Compliant", x1, cursor,
                    scale=0.46, color=CLR_GREEN, bg=(0,0,0), alpha=0.72)

        # Line 2: person ID  +  duration badge
        cursor -= LINE_H
        id_str = f"Person #{tid}"
        text_bg(img, id_str, x1, cursor,
                scale=0.50, color=CLR_WHITE, bg=CLR_DARK, alpha=0.75)
        if active:
            dur_str = f"{duration:.1f}s"
            text_bg(img, dur_str, x2 - 52, cursor,
                    scale=0.46, color=CLR_ORANGE, bg=CLR_DARK, alpha=0.75)

        # ── PPE detection sub-boxes with confidence ───────────────────────────
        for d in dets:
            bx1, by1, bx2, by2 = (int(v) for v in d["box"])
            is_bad = d["name"].startswith("no_")
            dc     = CLR_RED if is_bad else CLR_GREEN
            cv2.rectangle(img, (bx1, by1), (bx2, by2), dc, 1)
            lbl = f"{d['name'].replace('_',' ').title()} {int(d['conf']*100)}%"
            text_bg(img, lbl, bx1, by2 + 14,
                    scale=0.36, color=dc, bg=(0,0,0), alpha=0.60)

        # ── Tracking trail ────────────────────────────────────────────────────
        pts = list(self._tracks[tid]["history"])
        for i in range(1, len(pts)):
            p1 = (int(pts[i-1][0]), int(pts[i-1][1]))
            p2 = (int(pts[i][0]),   int(pts[i][1]))
            cv2.line(img, p1, p2, CLR_CYAN, 1)
        if pts:
            cv2.circle(img, (int(pts[-1][0]), int(pts[-1][1])),
                       4, (220, 0, 255), -1)

    # ── Main frame processor ───────────────────────────────────────────────────

    def process_frame(self, frame: np.ndarray, frame_no: int = 0):
        """
        Returns (annotated_frame, violation_dict, ppe_status_dict).
        violation_dict  : {track_id: bool}
        ppe_status_dict : {ppe_name: bool}  — True = at least one person wearing it
        """
        now  = time.time()
        viol = {}
        ppe_status = {n: True for n in PPE_PAIRS}   # optimistic default

        try:
            res = self.person_model.track(
                frame, persist=True, conf=self.conf, verbose=False)[0]

            any_viol   = False
            n_persons  = 0
            n_viol     = 0

            if (res.boxes is not None and
                    hasattr(res.boxes, "id") and res.boxes.id is not None):

                boxes = res.boxes.xywh.cpu()
                tids  = res.boxes.id.int().cpu().tolist()
                clss  = res.boxes.cls.cpu().tolist()

                for tid, cls, box in zip(tids, clss, boxes):
                    if int(cls) != 0:
                        continue
                    n_persons += 1
                    x, y, w, h = box

                    # Danger zone check
                    in_zone = (self.danger_zone is None or
                               cv2.pointPolygonTest(
                                   self.danger_zone,
                                   (float(x), float(y)), False) >= 0)

                    if in_zone:
                        missing, dets = self._check_ppe(box, frame)
                    else:
                        missing, dets = [], []

                    active, dur = self._update_track(
                        tid, missing, now, (float(x), float(y)))

                    viol[tid] = active

                    # Update frame-level PPE status
                    for item in missing:
                        ppe_status[item] = False

                    if active:
                        any_viol = True
                        n_viol  += 1
                        self.csv_log.log(frame_no, tid, missing)
                        self.shots.save(frame, box, tid)
                        for item in missing:
                            self.miss_counts[item] += 1
                        sec = int(now)
                        self._sec_bucket[sec] = self._sec_bucket.get(sec, 0) + 1

                    self._annotate(frame, box, tid, missing, active, dur, dets)

            # HUD
            hud_top_bar(frame, self._fps_display, n_persons, n_viol,
                        n_persons - n_viol)
            hud_checklist(frame, ppe_status)
            hud_danger_zone(frame, self.danger_zone)
            if any_viol:
                hud_violation_flash(frame, frame_no)
                self.total_viol_frames += 1

            self.total_frames += 1

        except Exception as e:
            print(f"[ERROR] process_frame #{frame_no}: {e}")

        return frame, viol, ppe_status

    # ── Video runner (used by CLI / run_detection.py) ─────────────────────────

    def run_on_video(self, source,
                     output_path: str = "output_ppe_detected.mp4",
                     stop_event: Optional[threading.Event] = None,
                     progress_cb=None):
        if stop_event is None:
            stop_event = threading.Event()
        if isinstance(source, str) and source.isdigit():
            source = int(source)

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise ValueError(f"Cannot open: {source}")

        W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        writer = cv2.VideoWriter(output_path,
                                  cv2.VideoWriter_fourcc(*"mp4v"),
                                  fps, (W, H))
        fn = 0
        t0 = time.time()
        fc = 0

        while not stop_event.is_set():
            ret, frame = cap.read()
            if not ret:
                break
            fn += 1;  fc += 1
            now = time.time()
            if now - t0 >= 0.5:
                self._fps_display = round(fc / (now - t0), 1)
                fc = 0;  t0 = now

            out_frame, _, _ = self.process_frame(frame, fn)
            writer.write(out_frame)
            if progress_cb:
                progress_cb(fn, total, self._fps_display)

        cap.release()
        writer.release()

        # Build per-second list
        if self._sec_bucket:
            lo, hi = min(self._sec_bucket), max(self._sec_bucket)
            self.viol_per_sec = [self._sec_bucket.get(s, 0)
                                  for s in range(lo, hi+1)]

        report = generate_summary_report(
            dict(self.miss_counts), self.viol_per_sec,
            self.total_frames, self.total_viol_frames)

        rate = 0.0 if self.total_frames == 0 else \
            max(0, (self.total_frames - self.total_viol_frames) /
                self.total_frames * 100)

        print("\n" + "="*56)
        print("  PPE DETECTION — SUMMARY")
        print("="*56)
        print(f"  Frames processed  : {self.total_frames}")
        print(f"  Violation frames  : {self.total_viol_frames}")
        print(f"  Compliance rate   : {rate:.1f}%")
        print(f"  Output video      : {output_path}")
        print(f"  CSV log           : {self.csv_log.PATH}")
        print(f"  Screenshots       : {self.shots.FOLDER}/")
        print(f"  Summary report    : {report}")
        print("="*56 + "\n")
        return output_path, report
