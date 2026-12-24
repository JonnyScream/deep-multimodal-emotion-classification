import numpy as np
import scipy.signal as signal

def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = signal.butter(order, [low, high], btype='band')
    return b, a

def apply_bandpass_filter(data, lowcut, highcut, fs, order=4):
    """
    Apply Butterworth bandpass filter along axis 0 (time).
    data shape: [N_samples, N_channels] or [N_samples]
    """
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    if data.ndim == 1:
        return signal.filtfilt(b, a, data)
    else:
        return signal.filtfilt(b, a, data, axis=0)

def preprocess_eeg(eeg_data: np.ndarray, fs: float = 250.0, lowcut: float = 1.0, highcut: float = 45.0, active_channels: list = None) -> np.ndarray:
    """
    Preprocess raw EEG data: select active channels and apply bandpass filter (1-45 Hz).
    eeg_data shape: [N_samples, N_total_channels] (e.g. 8 channels)
    """
    if active_channels is not None:
        eeg_data = eeg_data[:, active_channels]
    
    filtered = apply_bandpass_filter(eeg_data, lowcut, highcut, fs, order=4)
    return filtered.astype(np.float32)

def preprocess_fnirs(fnirs_data: np.ndarray, fs: float = 10.17, lowcut: float = 0.01, highcut: float = 0.20) -> np.ndarray:
    """
    Preprocess fNIRS data: apply bandpass filter (0.01-0.2 Hz) to remove slow drifts and high frequency noise.
    fnirs_data shape: [N_samples, N_channels]
    """
    filtered = apply_bandpass_filter(fnirs_data, lowcut, highcut, fs, order=4)
    return filtered.astype(np.float32)

def zscore_normalize(data: np.ndarray, axis: int = 0, eps: float = 1e-8) -> np.ndarray:
    """
    Z-score normalization per session or channel.
    """
    mean = np.mean(data, axis=axis, keepdims=True)
    std = np.std(data, axis=axis, keepdims=True)
    return (data - mean) / (std + eps)
