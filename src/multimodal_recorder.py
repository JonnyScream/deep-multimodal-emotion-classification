"""
Multimodal Synchronized Recorder
NIRx fNIRS + Unicorn EEG + Basler Camera (150fps)
כותב וידאו ישירות לדיסק — לא צובר ב-RAM
כולל שלב תצוגה מקדימה חיה (Live Preview) לבדיקת פנים, קליפ ראשון מוקפא ואותות fNIRS/EEG לפני תחילת ההקלטה
"""

import argparse
import os
import queue
import threading
from datetime import datetime

import cv2
import numpy as np
import yaml
from pylsl import StreamInfo, StreamInlet, StreamOutlet, local_clock, resolve_byprop
from pypylon import pylon

# ──────────────────────────────────────────────
# מיפוי רגשות
# ──────────────────────────────────────────────
EMOTION_LABELS = {"Rest": 0, "Positive": 1, "Neutral": 2, "Disgust": 3}

POSITIVE_KEYWORDS = {
    "dogtail", "cowcat", "polarbearseal", "godsnow", "catfalls",
    "penguinfall2", "pandaslide", "wolfcubs2", "polarbearcub1",
    "catmirror", "dogbranch", "catjumpingwoman", "pandarolling",
}
DISGUST_KEYWORDS = {
    "cucumbermaggots", "creepycrawli", "larva", "meat_maggots",
    "hairclog2", "minced_meat_moldy", "vomit", "catpuke3",
    "hairclog1", "larva_2", "toiletpicconverted", "spoiledmilk",
}


def classify_video_emotion(video_rel_path):
    stem = os.path.splitext(os.path.basename(video_rel_path.replace("\\", "/")))[0].lower()
    if stem in POSITIVE_KEYWORDS:
        return "Positive", EMOTION_LABELS["Positive"]
    if stem in DISGUST_KEYWORDS:
        return "Disgust", EMOTION_LABELS["Disgust"]
    return "Neutral", EMOTION_LABELS["Neutral"]


def resolve_experiments_dir(base_dir):
    """מאתר אוטומטית את תיקיית Experiments בין אם מריצים מהתיקייה הראשית או מתוך src/."""
    candidates = [
        base_dir,
        os.path.join("..", os.path.basename(os.path.normpath(base_dir))),
        "./Experiments",
        "../Experiments",
    ]
    for cand in candidates:
        if os.path.isdir(cand):
            return cand
    return base_dir


# ──────────────────────────────────────────────
# בניית timeline מה-CSV
# ──────────────────────────────────────────────
def build_experiment_timeline(stim_cfg, use_full_video_duration=True):
    timeline = []
    base_dir = resolve_experiments_dir(stim_cfg.get("video_base_dir", "./Experiments"))
    baseline_sec = float(stim_cfg.get("initial_baseline_sec", 30.0))
    subblock_rest = float(stim_cfg.get("inter_subblock_rest_sec", 12.0))
    block_rest = float(stim_cfg.get("inter_block_rest_sec", 15.0))

    if baseline_sec > 0:
        timeline.append({
            "kind": "rest", "duration": baseline_sec,
            "marker": "INITIAL_BASELINE",
            "emotion_name": "Rest", "emotion_id": EMOTION_LABELS["Rest"],
        })

    csv_files = stim_cfg.get("schedule_files", [])
    missing_videos = []

    for b_idx, csv_file in enumerate(csv_files):
        csv_path = os.path.join(base_dir, csv_file)
        if not os.path.exists(csv_path):
            raise FileNotFoundError(
                f"Schedule file not found: '{csv_path}'. "
                f"Verify that 'video_base_dir' points to your Experiments folder."
            )

        block_code = f"B{b_idx + 1}"
        videos = []
        with open(csv_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = [p.strip() for p in line.strip().split(",")]
                if not parts:
                    continue
                if parts[0] == "UDP" and len(parts) >= 3 and parts[2].isupper():
                    block_code = parts[2]
                elif parts[0] == "video" and len(parts) >= 5:
                    videos.append({
                        "start": float(parts[1]),
                        "rel_path": parts[2],
                        "end": float(parts[4]),
                    })

        videos.sort(key=lambda v: v["start"])
        prev_start = None
        for idx, vid in enumerate(videos):
            # מנוחת HRF של 12 שניות בין שלשות סרטונים (Positive / Neutral / Disgust) או בקפיצת זמן >10 שניות
            is_triplet_boundary = (idx > 0 and idx % 3 == 0)
            is_time_gap = (prev_start is not None and (vid["start"] - prev_start) > 10.0)
            if (is_triplet_boundary or is_time_gap) and subblock_rest > 0:
                timeline.append({
                    "kind": "rest", "duration": subblock_rest,
                    "marker": f"SUBBLOCK_REST_{block_code}_{idx}",
                    "emotion_name": "Rest", "emotion_id": EMOTION_LABELS["Rest"],
                })
            prev_start = vid["start"]

            emo_name, emo_id = classify_video_emotion(vid["rel_path"])
            full_path = os.path.normpath(
                os.path.join(base_dir, vid["rel_path"].replace("\\", "/"))
            )
            if not os.path.exists(full_path):
                missing_videos.append(full_path)
                vid_duration = max(0.5, vid["end"] - vid["start"])
            else:
                vid_duration = max(0.5, vid["end"] - vid["start"])
                if use_full_video_duration:
                    cap_tmp = cv2.VideoCapture(full_path)
                    v_fps = cap_tmp.get(cv2.CAP_PROP_FPS) or 30.0
                    v_frames = cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT)
                    cap_tmp.release()
                    if v_frames > 0:
                        vid_duration = v_frames / v_fps

            vid_name = os.path.splitext(os.path.basename(full_path))[0]
            timeline.append({
                "kind": "video",
                "video_path": full_path,
                "duration": vid_duration,
                "marker": f"VID_{block_code}_{emo_name}_{vid_name}",
                "emotion_name": emo_name,
                "emotion_id": emo_id,
            })

        if b_idx < len(csv_files) - 1 and block_rest > 0:
            timeline.append({
                "kind": "rest", "duration": block_rest,
                "marker": f"INTER_BLOCK_REST_AFTER_{block_code}",
                "emotion_name": "Rest", "emotion_id": EMOTION_LABELS["Rest"],
            })

    if missing_videos:
        sample_missing = "\n  - ".join(missing_videos[:5])
        raise FileNotFoundError(
            f"Missing {len(missing_videos)} stimulus video file(s), e.g.:\n  - {sample_missing}\n"
            f"Make sure you extracted 'Finalvid.zip' into '{os.path.join(base_dir, 'Finalvid')}'."
        )

    total_sec = sum(item["duration"] for item in timeline)
    print(f"[Stimuli] Built timeline with {len(timeline)} events (total duration: {total_sec / 60.0:.1f} min)")
    return timeline


def get_first_video_preview_frame(timeline, fallback_screen):
    """טוען את הפריים הראשון של הקליפ הראשון בציר הזמן כדי להציג אותו מוקפא לפני תחילת הניסוי."""
    for ev in timeline:
        if ev["kind"] == "video" and os.path.exists(ev["video_path"]):
            cap = cv2.VideoCapture(ev["video_path"])
            ret, frame = cap.read()
            cap.release()
            if ret and frame is not None:
                return frame
    return fallback_screen


# ──────────────────────────────────────────────
# כתיבת וידאו לדיסק ב-thread נפרד
# ──────────────────────────────────────────────
def disk_writer_thread(q, out_path, fps, frame_size):
    """
    רץ ב-thread נפרד.
    מקבל פריימים מה-queue וכותב ישירות לדיסק — ה-RAM לא נצבר.
    שולח None כסימן לסיום.
    """
    fourcc = cv2.VideoWriter_fourcc(*"FFV1")
    writer = cv2.VideoWriter(out_path, fourcc, fps, frame_size)
    if not writer.isOpened():
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        out_path = out_path.replace(".avi", "_mjpg.avi")
        writer = cv2.VideoWriter(out_path, fourcc, fps, frame_size)
        print(f"[Writer] FFV1 not available, falling back to MJPG: {out_path}")

    frames_written = 0
    while True:
        item = q.get()
        if item is None:
            break
        writer.write(item)
        frames_written += 1
        q.task_done()
    writer.release()
    print(f"[Writer] Done — {frames_written} frames written to {out_path}")


# ──────────────────────────────────────────────
# כלי עזר ובקרת סנכרון
# ──────────────────────────────────────────────
def make_fixation_screen(width=1280, height=720):
    screen = np.full((height, width, 3), 128, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    ts = cv2.getTextSize("+", font, 2.5, 4)[0]
    cv2.putText(screen, "+",
                ((width - ts[0]) // 2, (height + ts[1]) // 2),
                font, 2.5, (255, 255, 255), 4, cv2.LINE_AA)
    return screen


def render_operator_hud(img, phase_text, fnirs_ok, fnirs_count, eeg_enabled, eeg_ok, eeg_count, extra_hint=""):
    """מייצר עותק מוגדל וברור לתצוגת המפעיל עם חיווי חי על מצב המצלמה, fNIRS ו-EEG."""
    disp = cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR)
    overlay = disp.copy()
    cv2.rectangle(overlay, (0, 0), (640, 118), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.72, disp, 0.28, 0, disp)

    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(disp, phase_text, (12, 26), font, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

    fnirs_color = (0, 230, 0) if fnirs_ok else (0, 140, 255)
    fnirs_status = f"fNIRS (Aurora): OK ({fnirs_count} samples)" if fnirs_ok else "fNIRS (Aurora): WAITING FOR SIGNAL..."
    cv2.putText(disp, fnirs_status, (12, 54), font, 0.55, fnirs_color, 2, cv2.LINE_AA)

    if eeg_enabled:
        eeg_color = (0, 230, 0) if eeg_ok else (0, 140, 255)
        eeg_status = f"Unicorn EEG: OK ({eeg_count} samples)" if eeg_ok else "Unicorn EEG: WAITING FOR SIGNAL..."
        cv2.putText(disp, eeg_status, (12, 80), font, 0.55, eeg_color, 2, cv2.LINE_AA)
    else:
        cv2.putText(disp, "Unicorn EEG: DISABLED", (12, 80), font, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    if extra_hint:
        cv2.putText(disp, extra_hint, (12, 106), font, 0.50, (255, 255, 255), 1, cv2.LINE_AA)

    return disp


def load_config(path):
    candidates = [path]
    if path == "config.yaml":
        candidates.extend(["src/config.yaml", "config.yml", "src/config.yml"])
    for cand in candidates:
        if os.path.exists(cand):
            with open(cand, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)
    raise FileNotFoundError(f"Configuration file not found: {path}")


def create_session_dir(base_dir, subject_id):
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    sid = subject_id.strip() if subject_id and subject_id.strip() else "unknown"
    d = os.path.join(base_dir, f"{sid}_{ts}")
    os.makedirs(d, exist_ok=True)
    return d


def connect_lsl(stream_type, stream_name="", timeout=10.0, label="LSL"):
    streams = (resolve_byprop("name", stream_name, timeout=timeout)
               if stream_name else
               resolve_byprop("type", stream_type, timeout=timeout))
    if not streams:
        raise RuntimeError(
            f"No {label} stream found (type='{stream_type}', name='{stream_name}'). "
            f"Ensure the acquisition software is open and actively streaming."
        )
    inlet = StreamInlet(streams[0])
    info = inlet.info()
    print(f"[LSL] {label}: name='{info.name()}', ch={info.channel_count()}, "
          f"srate={info.nominal_srate():.2f} Hz")
    return inlet


def audit_sync_quality(frame_ts, fnirs_ts, eeg_ts=None, target_fps=150.0):
    print("\n--- Synchronization & Jitter Audit ---")
    if len(frame_ts) < 2:
        print("Not enough samples collected to compute timing statistics.")
        return target_fps

    frame_diffs = np.diff(frame_ts)
    mean_fps = 1.0 / np.mean(frame_diffs)
    jitter_ms = np.std(frame_diffs) * 1000.0
    max_gap_ms = np.max(frame_diffs) * 1000.0
    print(f"Camera FPS:        mean={mean_fps:.2f} Hz | jitter(std)={jitter_ms:.2f} ms | max_gap={max_gap_ms:.2f} ms")

    if fnirs_ts is not None and len(fnirs_ts) > 0:
        unique_fnirs_ts = np.unique(fnirs_ts)
        fnirs_diffs = np.diff(unique_fnirs_ts)
        mean_fnirs_hz = 1.0 / np.mean(fnirs_diffs) if len(fnirs_diffs) > 0 else 0.0
        sync_lag_ms = (frame_ts - fnirs_ts) * 1000.0
        print(f"fNIRS Stream Rate: mean={mean_fnirs_hz:.2f} Hz ({len(unique_fnirs_ts)} unique samples across {len(frame_ts)} frames)")
        print(f"fNIRS Sync Lag:    mean={np.mean(sync_lag_ms):.2f} ms | max={np.max(sync_lag_ms):.2f} ms")

    if eeg_ts is not None and len(eeg_ts) > 1:
        eeg_diffs = np.diff(eeg_ts)
        mean_eeg_hz = 1.0 / np.mean(eeg_diffs)
        print(f"EEG Stream Rate:   mean={mean_eeg_hz:.2f} Hz ({len(eeg_ts)} total high-rate samples collected)")

    return mean_fps


def zscore_channels(arr):
    mean = np.mean(arr, axis=0, keepdims=True)
    std = np.std(arr, axis=0, keepdims=True) + 1e-8
    return (arr - mean) / std


# ──────────────────────────────────────────────
# חלון training עם EEG מסונכרן
# ──────────────────────────────────────────────
def prepare_training_windows(
    fnirs_arr, labels_arr, fnirs_ts_arr,
    window_sec, overlap_ratio,
    fnirs_srate=10.17, fnirs_zscore=True,
    eeg_arr=None, eeg_ts_arr=None, eeg_zscore=True,
):
    """
    יוצר חלונות אימון מ-fNIRS ו-EEG.
    הוידאו נשמר כקובץ נפרד — לא נכנס לחלונות כדי לא לאכול RAM.
    """
    fnirs_proc = zscore_channels(fnirs_arr) if fnirs_zscore else fnirs_arr.copy()

    win_samples = max(1, int(round(window_sec * fnirs_srate)))
    step = max(1, int(round(win_samples * (1.0 - overlap_ratio))))
    n = len(fnirs_proc)

    if n < win_samples:
        print("[Windows] Not enough fNIRS samples for even one window.")
        return None, None, None

    has_eeg = eeg_arr is not None and eeg_ts_arr is not None and len(eeg_arr) > 0
    if has_eeg:
        eeg_proc = zscore_channels(eeg_arr) if eeg_zscore else eeg_arr.copy()
        eeg_diffs = np.diff(eeg_ts_arr)
        eeg_hz = (1.0 / np.mean(eeg_diffs)) if len(eeg_diffs) > 0 else 250.0
        eeg_win_len = max(1, int(round(window_sec * eeg_hz)))

    fnirs_wins, eeg_wins, y_wins = [], [], []

    for start in range(0, n - win_samples + 1, step):
        end = start + win_samples
        fnirs_wins.append(fnirs_proc[start:end])
        y_wins.append(int(np.bincount(labels_arr[start:end]).argmax()))

        if has_eeg:
            t0 = fnirs_ts_arr[start]
            t1 = fnirs_ts_arr[min(end - 1, len(fnirs_ts_arr) - 1)]
            mask = (eeg_ts_arr >= t0) & (eeg_ts_arr <= t1)
            seg = eeg_proc[mask]
            if len(seg) >= eeg_win_len:
                eeg_wins.append(seg[:eeg_win_len])
            elif len(seg) > 0:
                pad = np.zeros((eeg_win_len - len(seg), eeg_proc.shape[1]), dtype=np.float32)
                eeg_wins.append(np.vstack([seg, pad]))
            else:
                eeg_wins.append(np.zeros((eeg_win_len, eeg_proc.shape[1]), dtype=np.float32))

    X_fnirs = np.array(fnirs_wins, dtype=np.float32)
    X_eeg = np.array(eeg_wins, dtype=np.float32) if has_eeg and eeg_wins else None
    y = np.array(y_wins, dtype=np.int64)

    print(f"[Windows] fNIRS: {X_fnirs.shape}, EEG: {X_eeg.shape if X_eeg is not None else 'N/A'}, y: {y.shape}")
    return X_fnirs, X_eeg, y


# ──────────────────────────────────────────────
# לופ ראשי
# ──────────────────────────────────────────────
def run(cfg_path):
    cfg = load_config(cfg_path)
    exp_cfg = cfg["experiment"]
    cam_cfg = cfg["camera"]
    fnirs_cfg = cfg["fnirs"]
    eeg_cfg = cfg["eeg"]
    win_cfg = cfg["windowing"]
    stim_cfg = cfg.get("stimuli", {})

    subject_id = str(exp_cfg.get("subject_id", "")).strip() or input("Subject ID: ").strip()
    session_dir = create_session_dir(exp_cfg["base_output_dir"], subject_id)
    print(f"[Session] {session_dir}")

    with open(os.path.join(session_dir, "session_config.yml"), "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    marker_outlet = None
    if fnirs_cfg.get("send_lsl_markers", False):
        marker_info = StreamInfo("Emotion_Markers", "Markers", 1, 0, "string", "emotion_exp_markers")
        marker_outlet = StreamOutlet(marker_info)

    # 1. חיבור לזרמי LSL (fNIRS + EEG)
    fnirs_inlet = connect_lsl(fnirs_cfg["stream_type"], fnirs_cfg.get("stream_name", ""), label="fNIRS (Aurora)")
    eeg_enabled = bool(eeg_cfg.get("enabled", False))
    eeg_inlet = (connect_lsl(eeg_cfg["stream_type"], eeg_cfg.get("stream_name", ""), label="Unicorn EEG")
                 if eeg_enabled else None)

    # 2. הכנת timeline, מסך קיבוע, והפריים הראשון של הקליפ הראשון לתצוגה מקדימה
    use_full_video = bool(exp_cfg.get("use_full_video_duration", True))
    timeline = build_experiment_timeline(stim_cfg, use_full_video_duration=use_full_video) if stim_cfg.get("enabled", False) else []
    fixation = make_fixation_screen()
    frozen_first_frame = get_first_video_preview_frame(timeline, fixation)

    # 3. מצלמת Basler — 150fps
    target_fps = float(cam_cfg.get("target_fps", 150.0))
    resize_dim = tuple(cam_cfg["resize_dim"]) if cam_cfg.get("resize_dim") else None
    frame_size = tuple(resize_dim) if resize_dim else (1280, 720)

    camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
    camera.Open()
    try:
        camera.AcquisitionFrameRateEnable.Value = True
        camera.AcquisitionFrameRate.Value = target_fps
        print(f"[Camera] Hardware frame rate capped at {target_fps} FPS.")
    except Exception as e:
        print(f"[Camera] Warning: could not set FPS: {e}")

    converter = pylon.ImageFormatConverter()
    converter.OutputPixelFormat = pylon.PixelType_BGR8packed
    converter.OutputBitAlignment.Value = pylon.OutputBitAlignment_MsbAligned

    # writer thread — מופעל מראש אך לא מקבל פריימים עד שהניסוי מתחיל בפועל
    video_path = os.path.join(session_dir, "face_video.avi")
    write_queue = queue.Queue(maxsize=int(target_fps * 3))
    writer_th = threading.Thread(
        target=disk_writer_thread,
        args=(write_queue, video_path, target_fps, frame_size),
        daemon=True,
    )
    writer_th.start()

    # הפעלת המצלמה לתצוגה מקדימה חיה (ללא שמירה לדיסק/RAM עדיין)
    camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

    stim_win = "Subject_Stimulus"
    if timeline:
        cv2.namedWindow(stim_win, cv2.WND_PROP_FULLSCREEN)
        if stim_cfg.get("fullscreen", True):
            cv2.setWindowProperty(stim_win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # האזנה ללחיצת ENTER בטרמינל במקביל לתצוגה החיה
    start_experiment_event = threading.Event()

    def _wait_for_terminal_enter():
        try:
            input()
            start_experiment_event.set()
        except EOFError:
            pass

    enter_thread = threading.Thread(target=_wait_for_terminal_enter, daemon=True)
    enter_thread.start()

    print("\n=========================================================================")
    print("  LIVE PREVIEW MODE (NOT RECORDING YET)")
    print("  1. Check participant face framing/focus in 'Operator Preview'.")
    print("  2. Check frozen first clip frame on 'Subject_Stimulus'.")
    print("  3. Verify fNIRS & EEG status indicators are GREEN (OK).")
    print("  >>> Press ENTER in terminal (or SPACE/ENTER in preview window) to START <<<")
    print("=========================================================================\n")

    aligned_fnirs, aligned_labels = [], []
    frame_timestamps, fnirs_timestamps = [], []
    eeg_samples_all, eeg_timestamps_all = [], []
    event_log = []

    latest_fnirs_sample, latest_fnirs_ts = None, None
    preview_fnirs_count = 0
    preview_eeg_count = 0
    aborted_in_preview = False

    try:
        # ──────────────────────────────────────────────────────
        # שלב א': תצוגה מקדימה חיה לפני תחילת הניסוי (ללא הקלטה)
        # ──────────────────────────────────────────────────────
        while camera.IsGrabbing() and not start_experiment_event.is_set():
            while True:
                s, ts = fnirs_inlet.pull_sample(timeout=0.0)
                if s is None:
                    break
                latest_fnirs_sample, latest_fnirs_ts = s, ts
                preview_fnirs_count += 1

            if eeg_inlet is not None:
                _, timestamps = eeg_inlet.pull_chunk(timeout=0.0)
                if timestamps:
                    preview_eeg_count += len(timestamps)

            grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            if not grabResult.GrabSucceeded():
                grabResult.Release()
                continue

            img = converter.Convert(grabResult).GetArray()
            if resize_dim is not None:
                img = cv2.resize(img, resize_dim, interpolation=cv2.INTER_AREA)

            if timeline:
                cv2.imshow(stim_win, frozen_first_frame)

            hud = render_operator_hud(
                img,
                phase_text="PREVIEW ONLY (NOT RECORDING)",
                fnirs_ok=(preview_fnirs_count > 0),
                fnirs_count=preview_fnirs_count,
                eeg_enabled=eeg_enabled,
                eeg_ok=(preview_eeg_count > 0),
                eeg_count=preview_eeg_count,
                extra_hint="Press ENTER in terminal (or SPACE) to START | Q/ESC = quit",
            )
            cv2.imshow("Operator Preview (Q/ESC = abort)", hud)

            key = cv2.waitKey(1) & 0xFF
            if key in (13, 10, 32):  # ENTER or SPACE in preview window
                start_experiment_event.set()
            elif key in (ord("q"), ord("Q"), 27):
                print("Experiment aborted during live preview (no data recorded).")
                aborted_in_preview = True
                grabResult.Release()
                break

            grabResult.Release()

        if aborted_in_preview:
            return

        # ניקוי שאריות buffer ישנות רגע לפני תחילת ההקלטה כדי שהסנכרון יתחיל נקי מ-t=0
        while True:
            s, ts = fnirs_inlet.pull_sample(timeout=0.0)
            if s is None:
                break
            latest_fnirs_sample, latest_fnirs_ts = s, ts
        if eeg_inlet is not None:
            eeg_inlet.pull_chunk(timeout=0.0)

        print(">>> EXPERIMENT STARTED — RECORDING IN PROGRESS <<<")

        # ──────────────────────────────────────────────────────
        # שלב ב': ריצת הניסוי והקלטה מסונכרנת ברקע
        # ──────────────────────────────────────────────────────
        event_idx = -1
        event_start_clock = None
        vid_cap = None
        vid_fps = 30.0
        cur_vf = 0
        video_ended = False
        current_emotion_id = EMOTION_LABELS["Rest"]
        current_marker = "IDLE"
        frames_captured = 0
        waiting_printed = False

        while camera.IsGrabbing():
            # 1. fNIRS — משיכת הדגימה האחרונה
            while True:
                s, ts = fnirs_inlet.pull_sample(timeout=0.0)
                if s is None:
                    break
                latest_fnirs_sample, latest_fnirs_ts = s, ts

            # 2. EEG — משיכת דגימות חדשות
            if eeg_inlet is not None:
                samples, timestamps = eeg_inlet.pull_chunk(timeout=0.0)
                if timestamps and latest_fnirs_sample is not None:
                    num_eeg_ch = eeg_cfg.get("num_eeg_channels", 8)
                    for s, t in zip(samples, timestamps):
                        eeg_samples_all.append(s[:num_eeg_ch])
                        eeg_timestamps_all.append(t)

            # 3. פריים ממצלמת Basler
            grabResult = camera.RetrieveResult(5000, pylon.TimeoutHandling_ThrowException)
            if not grabResult.GrabSucceeded():
                grabResult.Release()
                continue

            if latest_fnirs_sample is None:
                if not waiting_printed:
                    print("[Sync] Waiting for first fNIRS sample from Aurora...")
                    waiting_printed = True
                grabResult.Release()
                continue

            now = local_clock()

            # 4. ניהול timeline
            if timeline:
                need_next = (
                    (event_idx == -1)
                    or ((now - event_start_clock) >= timeline[event_idx]["duration"])
                    or (use_full_video and video_ended)
                )
                if need_next:
                    if vid_cap is not None:
                        vid_cap.release()
                        vid_cap = None
                    event_idx += 1
                    if event_idx >= len(timeline):
                        if marker_outlet is not None:
                            marker_outlet.push_sample(["EXPERIMENT_COMPLETE"])
                        print("All stimulus blocks finished!")
                        grabResult.Release()
                        break

                    ev = timeline[event_idx]
                    event_start_clock = now
                    cur_vf = 0
                    video_ended = False
                    current_emotion_id = ev["emotion_id"]
                    current_marker = ev["marker"]
                    if marker_outlet is not None:
                        marker_outlet.push_sample([current_marker])
                    event_log.append((now, current_marker, ev["emotion_name"], current_emotion_id))
                    print(f"[{frames_captured} frames] -> {current_marker} ({ev['emotion_name']})")

                    if ev["kind"] == "video":
                        vid_cap = cv2.VideoCapture(ev["video_path"])
                        vid_fps = vid_cap.get(cv2.CAP_PROP_FPS) or 30.0

                ev = timeline[event_idx]
                if ev["kind"] == "rest":
                    cv2.imshow(stim_win, fixation)
                elif ev["kind"] == "video" and vid_cap is not None and not video_ended:
                    target_vf = int((now - event_start_clock) * vid_fps)
                    if target_vf >= cur_vf:
                        vframe = None
                        while cur_vf <= target_vf:
                            ret, vf = vid_cap.read()
                            if not ret:
                                video_ended = True
                                break
                            vframe = vf
                            cur_vf += 1
                        if vframe is not None:
                            cv2.imshow(stim_win, vframe)

            # 5. כתיבת הפריים הנקי לדיסק (ללא HUD)
            img = converter.Convert(grabResult).GetArray()
            if resize_dim is not None:
                img = cv2.resize(img, resize_dim, interpolation=cv2.INTER_AREA)

            try:
                write_queue.put_nowait(img)
            except queue.Full:
                print(f"[Warning] Write queue full at frame {frames_captured} — frame dropped")

            aligned_fnirs.append(latest_fnirs_sample)
            aligned_labels.append(current_emotion_id)
            frame_timestamps.append(now)
            fnirs_timestamps.append(latest_fnirs_ts)

            frames_captured += 1

            # עדכון תצוגת המפעיל עם חיווי הקלטה פעילה
            if frames_captured % 3 == 0:
                hud = render_operator_hud(
                    img,
                    phase_text=f"RECORDING | Event: {current_marker}",
                    fnirs_ok=True,
                    fnirs_count=len(aligned_fnirs),
                    eeg_enabled=eeg_enabled,
                    eeg_ok=(len(eeg_samples_all) > 0),
                    eeg_count=len(eeg_samples_all),
                    extra_hint="Press Q or ESC to abort and save",
                )
                cv2.imshow("Operator Preview (Q/ESC = abort)", hud)

            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q"), 27):
                print("Experiment aborted manually.")
                grabResult.Release()
                break

            grabResult.Release()

    finally:
        if "vid_cap" in locals() and vid_cap is not None:
            vid_cap.release()
        camera.StopGrabbing()
        camera.Close()
        cv2.destroyAllWindows()

        write_queue.put(None)
        writer_th.join()

        if aborted_in_preview or len(aligned_fnirs) == 0:
            if os.path.exists(video_path) and os.path.getsize(video_path) == 0:
                os.remove(video_path)
            print("[Session] No samples were recorded.")
            return

        print(f"[Camera] {frames_captured} frames captured -> {video_path}")

        X_fnirs = np.array(aligned_fnirs, dtype=np.float32)
        y_aligned = np.array(aligned_labels, dtype=np.int64)
        frame_ts_arr = np.array(frame_timestamps, dtype=np.float64)
        fnirs_ts_arr = np.array(fnirs_timestamps, dtype=np.float64)

        np.save(os.path.join(session_dir, "X_fnirs_aligned.npy"), X_fnirs)
        np.save(os.path.join(session_dir, "y_aligned.npy"), y_aligned)
        np.save(os.path.join(session_dir, "frame_timestamps.npy"), frame_ts_arr)
        np.save(os.path.join(session_dir, "fnirs_timestamps.npy"), fnirs_ts_arr)

        with open(os.path.join(session_dir, "event_markers.csv"), "w", encoding="utf-8") as f:
            f.write("lsl_timestamp,marker,emotion_name,emotion_id\n")
            for row in event_log:
                f.write(f"{row[0]:.6f},{row[1]},{row[2]},{row[3]}\n")

        X_eeg_raw, eeg_ts_arr = None, None
        if eeg_inlet is not None and len(eeg_samples_all) > 0:
            X_eeg_raw = np.array(eeg_samples_all, dtype=np.float32)
            eeg_ts_arr = np.array(eeg_timestamps_all, dtype=np.float64)
            np.save(os.path.join(session_dir, "X_eeg_raw.npy"), X_eeg_raw)
            np.save(os.path.join(session_dir, "eeg_timestamps.npy"), eeg_ts_arr)
            print(f"[EEG] {len(X_eeg_raw)} samples saved")

        audit_sync_quality(frame_ts_arr, fnirs_ts_arr, eeg_ts_arr, target_fps=target_fps)

        if len(X_fnirs) > 0:
            fnirs_srate = fnirs_cfg.get("expected_srate", 10.17)
            active_eeg_idx = eeg_cfg.get("active_channel_indices")
            X_eeg_for_win = (
                X_eeg_raw[:, active_eeg_idx]
                if (X_eeg_raw is not None and active_eeg_idx)
                else X_eeg_raw
            )
            X_fnirs_win, X_eeg_win, y_win = prepare_training_windows(
                fnirs_arr=X_fnirs, labels_arr=y_aligned, fnirs_ts_arr=fnirs_ts_arr,
                window_sec=float(win_cfg["window_seconds"]),
                overlap_ratio=float(win_cfg["overlap_ratio"]),
                fnirs_srate=fnirs_srate,
                fnirs_zscore=fnirs_cfg.get("zscore_normalize", True),
                eeg_arr=X_eeg_for_win, eeg_ts_arr=eeg_ts_arr,
                eeg_zscore=eeg_cfg.get("zscore_normalize", True),
            )
            if X_fnirs_win is not None:
                np.save(os.path.join(session_dir, "X_fnirs_windows.npy"), X_fnirs_win)
                np.save(os.path.join(session_dir, "y_windows.npy"), y_win)
                if X_eeg_win is not None:
                    np.save(os.path.join(session_dir, "X_eeg_windows.npy"), X_eeg_win)

        print(f"\nSession complete. All data saved to:\n  {session_dir}")
        print("\nOutput files:")
        for f in sorted(os.listdir(session_dir)):
            size = os.path.getsize(os.path.join(session_dir, f))
            print(f"  {f:40s} {size/1e6:.1f} MB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal fNIRS+EEG+Camera Recorder")
    parser.add_argument("--config", default="config.yaml", help="Path to YAML config file")
    args = parser.parse_args()
    run(args.config)
