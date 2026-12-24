import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Any

class MultimodalWindowBuilder:
    """
    Builds aligned temporal windows across modalities (video, EEG, fNIRS)
    using LSL timestamps and handling configurable per-modality time lags (e.g., HRF lag for fNIRS).
    """
    def __init__(self, window_sec: float = 4.0, stride_sec: float = 1.0, modality_lags_sec: Dict[str, float] = None):
        self.window_sec = window_sec
        self.stride_sec = stride_sec
        self.modality_lags_sec = modality_lags_sec or {"video": 0.0, "eeg": 0.0, "fnirs": 4.0}

    def extract_windows_for_session(self, session_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Extracts sliding windows from session recordings based on event markers or continuous aligned arrays.
        session_data contains:
        - X_video_aligned, X_eeg_raw, X_fnirs_aligned
        - frame_timestamps, eeg_timestamps, fnirs_timestamps
        - y_aligned (frame-level labels)
        """
        y_aligned = session_data.get("y_aligned")
        frame_timestamps = session_data.get("frame_timestamps")
        
        if y_aligned is None or frame_timestamps is None:
            return []

        n_frames = len(frame_timestamps)
        fps = 150.0  # Basler camera fps
        window_frames = int(self.window_sec * fps)
        stride_frames = int(self.stride_sec * fps)

        windows = []
        
        for start_idx in range(0, n_frames - window_frames + 1, stride_frames):
            end_idx = start_idx + window_frames
            t_start = frame_timestamps[start_idx]
            t_end = frame_timestamps[end_idx - 1]

            # Majority vote or center label for the window
            window_labels = y_aligned[start_idx:end_idx]
            # Exclude 0=Rest if only interested in emotional clips, or keep if multi-class
            label = int(np.bincount(window_labels).argmax())

            window_info = {
                "subject_id": session_data.get("subject_id", "unknown"),
                "session_id": session_data.get("session_id", "unknown"),
                "t_start": t_start,
                "t_end": t_end,
                "label": label,
                "video_indices": (start_idx, end_idx),
            }

            # Map timestamps to EEG and fNIRS indices with respective lags
            eeg_ts = session_data.get("eeg_timestamps")
            if eeg_ts is not None and len(eeg_ts) > 0:
                lag_eeg = self.modality_lags_sec.get("eeg", 0.0)
                eeg_t_start = t_start + lag_eeg
                eeg_t_end = t_end + lag_eeg
                eeg_start_idx = np.searchsorted(eeg_ts, eeg_t_start, side='left')
                eeg_end_idx = np.searchsorted(eeg_ts, eeg_t_end, side='right')
                window_info["eeg_indices"] = (int(eeg_start_idx), int(eeg_end_idx))

            fnirs_ts = session_data.get("fnirs_timestamps")
            if fnirs_ts is not None and len(fnirs_ts) > 0:
                lag_fnirs = self.modality_lags_sec.get("fnirs", 4.0) # Default 4s HRF lag
                fnirs_t_start = t_start + lag_fnirs
                fnirs_t_end = t_end + lag_fnirs
                fnirs_start_idx = np.searchsorted(fnirs_ts, fnirs_t_start, side='left')
                fnirs_end_idx = np.searchsorted(fnirs_ts, fnirs_t_end, side='right')
                window_info["fnirs_indices"] = (int(fnirs_start_idx), int(fnirs_end_idx))

            windows.append(window_info)

        return windows
