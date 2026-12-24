import numpy as np
import cv2
import torch

def compute_laser_speckle_contrast(video_frames: np.ndarray, kernel_size: int = 5) -> np.ndarray:
    """
    Compute Laser Speckle Contrast (LSC) or Blood Flow Index approximation.
    K = std(I) / mean(I) over a local spatial window.
    video_frames shape: [N_frames, H, W, 3] (uint8 or float)
    Returns speckle contrast frames: [N_frames, H, W, 3] (float32)
    """
    if video_frames.dtype == np.uint8:
        frames = video_frames.astype(np.float32) / 255.0
    else:
        frames = video_frames.copy()

    n_frames, h, w, c = frames.shape
    speckle_output = np.zeros_like(frames)

    # Use uniform filter / box filter for local mean and mean of squares
    for t in range(n_frames):
        for ch in range(c):
            img = frames[t, :, :, ch]
            mean = cv2.blur(img, (kernel_size, kernel_size))
            mean_sq = cv2.blur(img ** 2, (kernel_size, kernel_size))
            variance = np.maximum(mean_sq - mean ** 2, 0.0)
            std = np.sqrt(variance)
            # Speckle contrast K = std / mean
            with np.errstate(divide='ignore', invalid='ignore'):
                k = std / (mean + 1e-6)
                k = np.nan_to_num(k, nan=0.0, posinf=1.0, neginf=0.0)
            speckle_output[t, :, :, ch] = k

    return speckle_output.astype(np.float32)

def apply_video_transforms(frames: np.ndarray, mode: str = "raw", image_size: tuple = (224, 224)) -> torch.Tensor:
    """
    Transform video frames:
    - mode: "raw" or "speckle"
    - resizes frames to image_size, normalizes to [0, 1] (or ImageNet stats), and permutes to [C, T, H, W] for PyTorch 3D CNNs / VideoMAE.
    """
    n_frames = frames.shape[0]
    resized_frames = np.zeros((n_frames, image_size[0], image_size[1], frames.shape[3]), dtype=np.float32)
    
    for t in range(n_frames):
        resized_frames[t] = cv2.resize(frames[t], image_size)
        
    if mode == "speckle":
        resized_frames = compute_laser_speckle_contrast(resized_frames)
    else:
        if resized_frames.dtype == np.uint8:
            resized_frames = resized_frames.astype(np.float32) / 255.0

    # Permute from [T, H, W, C] to [C, T, H, W]
    tensor_data = torch.from_numpy(resized_frames).permute(3, 0, 1, 2)
    return tensor_data
