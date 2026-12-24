import os
import glob
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import LeaveOneGroupOut, GroupKFold
from typing import List, Dict, Any, Tuple

from .preprocessing import preprocess_eeg, preprocess_fnirs, zscore_normalize
from .speckle_transforms import apply_video_transforms

class MultimodalDataset(Dataset):
    """
    PyTorch Dataset supporting multi-modal inputs (video/speckle, EEG, fNIRS)
    with memory-efficient loading and dynamic modality selection.
    """
    def __init__(self, sessions_data: List[Dict[str, Any]], windows: List[Dict[str, Any]], config: Dict[str, Any]):
        self.sessions_data = {s["session_id"]: s for s in sessions_data}
        self.windows = windows
        self.config = config
        self.active_modalities = config["data"]["active_modalities"]
        self.video_mode = config["data"].get("video_mode", "raw")
        self.image_size = tuple(config["data"].get("image_size", [224, 224]))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        win = self.windows[idx]
        session_id = win["session_id"]
        session = self.sessions_data[session_id]

        sample = {
            "label": torch.tensor(win["label"], dtype=torch.long)
        }

        # 1. Video / Speckle Modality
        if "video" in self.active_modalities:
            v_start, v_end = win["video_indices"]
            # Check if memory mapped array or regular array
            video_raw = session["X_video_aligned"][v_start:v_end]
            video_tensor = apply_video_transforms(video_raw, mode=self.video_mode, image_size=self.image_size)
            sample["video"] = video_tensor # shape [C, T, H, W]

        # 2. EEG Modality
        if "eeg" in self.active_modalities:
            eeg_indices = win.get("eeg_indices")
            eeg_raw = session["X_eeg_raw"]
            if eeg_indices is not None:
                e_start, e_end = eeg_indices
                eeg_chunk = eeg_raw[e_start:e_end]
                # If chunk is empty or out of bounds, pad or slice safely
                if len(eeg_chunk) == 0:
                    eeg_chunk = np.zeros((1000, eeg_raw.shape[1]), dtype=np.float32)
            else:
                eeg_chunk = eeg_raw[:1000]
            
            # Preprocess EEG (bandpass + active channels)
            active_channels = config_get(self.config, ["data", "preprocessing", "eeg_active_channels"], [0,1,2,3,4,5,7])
            eeg_processed = preprocess_eeg(eeg_chunk, fs=250.0, active_channels=active_channels)
            eeg_processed = zscore_normalize(eeg_processed)
            # Permute to [C, T] for PyTorch 1D CNNs
            sample["eeg"] = torch.from_numpy(eeg_processed).float().T

        # 3. fNIRS Modality
        if "fnirs" in self.active_modalities:
            fnirs_indices = win.get("fnirs_indices")
            fnirs_raw = session["X_fnirs_aligned"]
            if fnirs_indices is not None:
                f_start, f_end = fnirs_indices
                fnirs_chunk = fnirs_raw[f_start:f_end]
                if len(fnirs_chunk) == 0:
                    fnirs_chunk = np.zeros((40, fnirs_raw.shape[1]), dtype=np.float32)
            else:
                fnirs_chunk = fnirs_raw[:40]

            fnirs_processed = preprocess_fnirs(fnirs_chunk, fs=10.17)
            fnirs_processed = zscore_normalize(fnirs_processed)
            sample["fnirs"] = torch.from_numpy(fnirs_processed).float().T

        return sample

def config_get(d, keys, default=None):
    for k in keys:
        if isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return default
    return d

def get_train_val_loaders(sessions_data: List[Dict[str, Any]], windows: List[Dict[str, Any]], config: Dict[str, Any], val_subject_id: str) -> Tuple[DataLoader, DataLoader]:
    train_windows = [w for w in windows if w["subject_id"] != val_subject_id]
    val_windows = [w for w in windows if w["subject_id"] == val_subject_id]

    train_dataset = MultimodalDataset(sessions_data, train_windows, config)
    val_dataset = MultimodalDataset(sessions_data, val_windows, config)

    batch_size = config["training"]["batch_size"]
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True)

    return train_loader, val_loader

def load_all_sessions(base_dir: str) -> List[Dict[str, Any]]:
    """
    Finds and loads all session data from base_dir.
    Returns a list of dictionaries, one per session.
    """
    session_dirs = [d for d in glob.glob(os.path.join(base_dir, "*_*")) if os.path.isdir(d)]
    all_sessions = []
    
    for s_dir in session_dirs:
        session_id = os.path.basename(s_dir)
        # Extract subject_id from folder name like 'S001_20231010_120000'
        subject_id = session_id.split("_")[0]
        
        session_data = {
            "session_id": session_id,
            "subject_id": subject_id,
        }
        
        # Mapping filenames to keys
        file_map = {
            "frame_timestamps": "frame_timestamps.npy",
            "y_aligned": "y_aligned.npy",
            "X_video_aligned": "X_video_aligned.npy",
            "X_eeg_raw": "X_eeg_raw.npy",
            "eeg_timestamps": "eeg_timestamps.npy",
            "X_fnirs_aligned": "X_fnirs_aligned.npy",
            "fnirs_timestamps": "fnirs_timestamps.npy"
        }
        
        missing_critical = False
        for key, fname in file_map.items():
            fpath = os.path.join(s_dir, fname)
            if os.path.exists(fpath):
                # Use mmap_mode='r' for video to save RAM
                mmap = 'r' if "video" in key or "eeg" in key else None
                session_data[key] = np.load(fpath, mmap_mode=mmap)
            elif key in ["frame_timestamps", "y_aligned"]: # Critical files
                missing_critical = True
                break
        
        if not missing_critical:
            all_sessions.append(session_data)
            
    return all_sessions
