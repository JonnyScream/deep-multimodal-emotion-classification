import os
import glob
import json
import numpy as np
import pandas as pd
import scipy.signal as signal
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import balanced_accuracy_score, f1_score
from typing import Dict, Any, List, Tuple

def check_sync_jitter(timestamps: np.ndarray, expected_fps: float = None) -> float:
    """
    Computes timestamp jitter (standard deviation of inter-sample intervals in milliseconds).
    """
    if len(timestamps) < 2:
        return 0.0
    dt = np.diff(timestamps)
    jitter_ms = float(np.std(dt) * 1000.0)
    return jitter_ms

def compute_eeg_snr(eeg_data: np.ndarray, fs: float = 250.0) -> Dict[str, float]:
    """
    Computes SNR for EEG channels.
    Signal band: 1-45 Hz.
    Noise: High frequency (>50 Hz) and line noise harmonics.
    Returns channel-wise and average SNR in dB.
    """
    n_samples, n_channels = eeg_data.shape
    snr_per_channel = {}
    
    for ch in range(n_channels):
        ch_signal = eeg_data[:, ch]
        freqs, psd = signal.welch(ch_signal, fs=fs, nperseg=min(n_samples, int(fs * 2)))
        
        # Signal power in [1, 45] Hz
        sig_mask = (freqs >= 1.0) & (freqs <= 45.0)
        sig_power = np.trapz(psd[sig_mask], freqs[sig_mask]) if np.any(sig_mask) else 1e-12
        
        # Noise power in [48, 52] Hz (line noise) + [55, 100] Hz
        noise_mask = ((freqs >= 48.0) & (freqs <= 52.0)) | ((freqs >= 55.0) & (freqs <= 100.0))
        noise_power = np.trapz(psd[noise_mask], freqs[noise_mask]) if np.any(noise_mask) else 1e-12
        
        snr_db = 10.0 * np.log10(max(sig_power, 1e-12) / max(noise_power, 1e-12))
        snr_per_channel[f"ch_{ch}"] = float(snr_db)

    mean_snr = float(np.mean(list(snr_per_channel.values()))) if snr_per_channel else 0.0
    return {"mean_snr_db": mean_snr, "channel_snr_db": snr_per_channel}

def compute_fnirs_snr(fnirs_data: np.ndarray, fs: float = 10.17) -> Dict[str, float]:
    """
    Computes SNR for fNIRS channels.
    Hemodynamic signal band: 0.01 - 0.2 Hz.
    High-frequency noise band: > 0.5 Hz (excluding cardiac if desired, or high frequency instrument noise).
    Also calculates Coefficient of Variation (CV = std / mean * 100%).
    """
    n_samples, n_channels = fnirs_data.shape
    snr_per_channel = {}
    cv_per_channel = {}

    for ch in range(n_channels):
        sig = fnirs_data[:, ch]
        mean_val = np.abs(np.mean(sig))
        std_val = np.std(sig)
        cv = (std_val / (mean_val + 1e-8)) * 100.0
        cv_per_channel[f"ch_{ch}"] = float(cv)

        freqs, psd = signal.welch(sig, fs=fs, nperseg=min(n_samples, int(fs * 10)))
        sig_mask = (freqs >= 0.01) & (freqs <= 0.20)
        noise_mask = (freqs > 0.5)

        sig_power = np.trapz(psd[sig_mask], freqs[sig_mask]) if np.any(sig_mask) else 1e-12
        noise_power = np.trapz(psd[noise_mask], freqs[noise_mask]) if np.any(noise_mask) else 1e-12

        snr_db = 10.0 * np.log10(max(sig_power, 1e-12) / max(noise_power, 1e-12))
        snr_per_channel[f"ch_{ch}"] = float(snr_db)

    mean_snr = float(np.mean(list(snr_per_channel.values()))) if snr_per_channel else 0.0
    mean_cv = float(np.mean(list(cv_per_channel.values()))) if cv_per_channel else 0.0

    return {"mean_snr_db": mean_snr, "mean_cv_percent": mean_cv, "channel_snr_db": snr_per_channel}

def compute_event_locked_hrf(fnirs_data: np.ndarray, fnirs_timestamps: np.ndarray,
                             event_markers: pd.DataFrame, pre_stim_sec: float = 2.0,
                             post_stim_sec: float = 12.0) -> Dict[str, Any]:
    """
    Extracts event-locked HRF epochs (0 to 12s post-stimulus with -2 to 0s baseline correction)
    per emotion condition (Positive, Neutral, Disgust).
    """
    hrf_results = {}
    if "emotion_name" not in event_markers.columns or "lsl_timestamp" not in event_markers.columns:
        return hrf_results

    emotions = event_markers["emotion_name"].unique()
    for emo in emotions:
        if str(emo).lower() in ["rest", "baseline", "none", "nan"]:
            continue
        
        emo_events = event_markers[event_markers["emotion_name"] == emo]
        epochs = []

        for _, row in emo_events.iterrows():
            t_event = row["lsl_timestamp"]
            t_start = t_event - pre_stim_sec
            t_end = t_event + post_stim_sec

            idx_start = np.searchsorted(fnirs_timestamps, t_start, side='left')
            idx_zero = np.searchsorted(fnirs_timestamps, t_event, side='left')
            idx_end = np.searchsorted(fnirs_timestamps, t_end, side='right')

            if idx_start < 0 or idx_end > len(fnirs_data) or idx_start >= idx_zero or idx_zero >= idx_end:
                continue

            epoch = fnirs_data[idx_start:idx_end]
            baseline_len = idx_zero - idx_start
            baseline = np.mean(epoch[:baseline_len], axis=0, keepdims=True)
            epoch_corrected = epoch - baseline
            epochs.append(epoch_corrected)

        if epochs:
            # Resample or align to common length if small differences
            min_len = min(len(ep) for ep in epochs)
            stacked = np.array([ep[:min_len] for ep in epochs]) # [N_epochs, min_len, N_channels]
            mean_hrf = np.mean(stacked, axis=0) # [min_len, N_channels]
            hrf_results[str(emo)] = {
                "n_epochs": len(epochs),
                "peak_amplitude": float(np.max(np.abs(mean_hrf))),
                "mean_curve_shape": list(mean_hrf.shape)
            }

    return hrf_results

def evaluate_baseline_separability(features: np.ndarray, labels: np.ndarray, cv_folds: int = 5) -> Dict[str, float]:
    """
    Evaluates linear and non-linear baseline separability using
    Logistic Regression and Random Forest with cross-validation.
    """
    if len(features) < cv_folds * 2 or len(np.unique(labels)) < 2:
        return {
            "logistic_regression_acc": 0.0,
            "logistic_regression_f1": 0.0,
            "random_forest_acc": 0.0,
            "random_forest_f1": 0.0
        }

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)

    # 1. Logistic Regression
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr_acc_scores = cross_val_score(lr, features, labels, cv=skf, scoring='balanced_accuracy')
    lr_f1_scores = cross_val_score(lr, features, labels, cv=skf, scoring='f1_macro')

    # 2. Random Forest
    rf = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
    rf_acc_scores = cross_val_score(rf, features, labels, cv=skf, scoring='balanced_accuracy')
    rf_f1_scores = cross_val_score(rf, features, labels, cv=skf, scoring='f1_macro')

    return {
        "logistic_regression_acc": float(np.mean(lr_acc_scores)),
        "logistic_regression_f1": float(np.mean(lr_f1_scores)),
        "random_forest_acc": float(np.mean(rf_acc_scores)),
        "random_forest_f1": float(np.mean(rf_f1_scores))
    }

def run_data_audit_report(config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Runs comprehensive data quality audit across recorded sessions without modifying data.
    """
    audit_cfg = config.get("audit", config.get("data", {}))
    base_dir = audit_cfg.get("base_output_dir", "./Experiments")
    jitter_thresh = audit_cfg.get("sync_jitter_threshold_ms", 15.0)
    snr_thresh = audit_cfg.get("snr_threshold_db", 3.0)

    session_dirs = [d for d in glob.glob(os.path.join(base_dir, "*_*")) if os.path.isdir(d)]
    
    audit_results = {
        "total_sessions_found": len(session_dirs),
        "sessions": [],
        "overall_status": "PASSED"
    }

    for s_dir in session_dirs:
        session_id = os.path.basename(s_dir)
        session_info = {"session_id": session_id, "status": "OK", "issues": []}

        # Check files existence
        expected_files = {
            "video_timestamps": "frame_timestamps.npy",
            "labels": "y_aligned.npy",
            "eeg_raw": "X_eeg_raw.npy",
            "eeg_timestamps": "eeg_timestamps.npy",
            "fnirs_raw": "X_fnirs_aligned.npy",
            "fnirs_timestamps": "fnirs_timestamps.npy",
            "markers": "event_markers.csv"
        }

        loaded_data = {}
        for key, fname in expected_files.items():
            fpath = os.path.join(s_dir, fname)
            if not os.path.exists(fpath):
                session_info["issues"].append(f"Missing {fname}")
                session_info["status"] = "WARNING"
            else:
                try:
                    if fname.endswith(".npy"):
                        loaded_data[key] = np.load(fpath, mmap_mode='r')
                    elif fname.endswith(".csv"):
                        loaded_data[key] = pd.read_csv(fpath)
                except Exception as e:
                    session_info["issues"].append(f"Error loading {fname}: {str(e)}")

        # 1. Sync Jitter Check
        if "video_timestamps" in loaded_data:
            v_jitter = check_sync_jitter(loaded_data["video_timestamps"])
            session_info["video_jitter_ms"] = v_jitter
            if v_jitter > jitter_thresh:
                session_info["issues"].append(f"High video jitter: {v_jitter:.2f} ms")

        # 2. EEG SNR Check
        if "eeg_raw" in loaded_data:
            eeg_arr = np.array(loaded_data["eeg_raw"])
            eeg_snr = compute_eeg_snr(eeg_arr, fs=250.0)
            session_info["eeg_snr"] = eeg_snr
            if eeg_snr["mean_snr_db"] < snr_thresh:
                session_info["issues"].append(f"Low EEG SNR: {eeg_snr['mean_snr_db']:.2f} dB")

        # 3. fNIRS SNR Check
        if "fnirs_raw" in loaded_data:
            fnirs_arr = np.array(loaded_data["fnirs_raw"])
            fnirs_snr = compute_fnirs_snr(fnirs_arr, fs=10.17)
            session_info["fnirs_snr"] = fnirs_snr

        # 4. Event-locked HRF block averaging (0-12s post stimulus)
        if "fnirs_raw" in loaded_data and "fnirs_timestamps" in loaded_data and "markers" in loaded_data:
            hrf_stats = compute_event_locked_hrf(
                np.array(loaded_data["fnirs_raw"]),
                np.array(loaded_data["fnirs_timestamps"]),
                loaded_data["markers"],
                pre_stim_sec=2.0,
                post_stim_sec=12.0
            )
            session_info["hrf_block_averaging"] = hrf_stats

        # 5. Baseline Separability Check using extracted summary statistics
        if "labels" in loaded_data:
            labels = np.array(loaded_data["labels"])
            # Subsample frames for feature extraction
            step = max(1, len(labels) // 200)
            sub_labels = labels[::step]
            
            features = []
            if "eeg_raw" in loaded_data:
                eeg_sub = np.array(loaded_data["eeg_raw"])[::max(1, len(loaded_data["eeg_raw"]) // len(sub_labels))]
                features.append(eeg_sub[:len(sub_labels)])
            if "fnirs_raw" in loaded_data:
                fnirs_sub = np.array(loaded_data["fnirs_raw"])[::max(1, len(loaded_data["fnirs_raw"]) // len(sub_labels))]
                features.append(fnirs_sub[:len(sub_labels)])

            if features:
                min_n = min(len(sub_labels), min(len(f) for f in features))
                X = np.hstack([f[:min_n] for f in features])
                y = sub_labels[:min_n]
                # Filter valid labels (ignore rest 0 if multi-class classification only on stimuli, or keep all)
                valid_mask = ~np.isnan(y)
                if np.sum(valid_mask) > 10:
                    sep_results = evaluate_baseline_separability(X[valid_mask], y[valid_mask].astype(int))
                    session_info["baseline_separability"] = sep_results

        audit_results["sessions"].append(session_info)

    out_file = audit_cfg.get("output_report_path", "./outputs/data_audit_report.json")
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w") as f:
        json.dump(audit_results, f, indent=2)

    return audit_results
