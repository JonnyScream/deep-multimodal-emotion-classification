import argparse
import os
import cv2
import numpy as np


def convert_avi_to_mp4(avi_path):
    mp4_path = os.path.splitext(avi_path)[0] + "_preview.mp4"
    if os.path.exists(mp4_path):
        print(f"[Skip] Already exists: {mp4_path}")
        return

    cap = cv2.VideoCapture(avi_path)
    if not cap.isOpened():
        print(f"[Error] Could not open: {avi_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 150.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(mp4_path, fourcc, fps, (width, height))

    print(f"[Converting MP4] {avi_path} ({total_frames} frames @ {fps:.1f} FPS) -> {mp4_path}")
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)
        count += 1
        if count % 1500 == 0:
            print(f"  Processed {count}/{total_frames} frames...")

    cap.release()
    out.release()
    print(f"[Done] Saved {count} frames to {mp4_path}\n")


def convert_avi_to_npy(avi_path, out_npy_path=None):
    if out_npy_path is None:
        out_npy_path = os.path.join(os.path.dirname(avi_path), "X_video_aligned.npy")

    if os.path.exists(out_npy_path):
        print(f"[Skip] Already exists: {out_npy_path}")
        return

    cap = cv2.VideoCapture(avi_path)
    if not cap.isOpened():
        print(f"[Error] Could not open video: {avi_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    print(f"[Converting NPY] {avi_path} ({total_frames} frames) -> {out_npy_path}")
    # Creates memory-mapped .npy directly on disk to prevent RAM exhaustion
    mmap_arr = np.lib.format.open_memmap(
        out_npy_path,
        mode="w+",
        dtype=np.uint8,
        shape=(total_frames, height, width, 3),
    )

    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or idx >= total_frames:
            break
        # Convert BGR (OpenCV) to standard RGB
        mmap_arr[idx] = frame[..., ::-1]
        idx += 1

    mmap_arr.flush()
    cap.release()
    print(f"[Done] Saved {idx} frames to {out_npy_path} | shape={mmap_arr.shape}, dtype={mmap_arr.dtype}\n")


def process_video(file_path):
    convert_avi_to_mp4(file_path)
    convert_avi_to_npy(file_path)


def main():
    parser = argparse.ArgumentParser(description="Convert FFV1 AVI recordings to playable MP4 and RGB NPY")
    parser.add_argument(
        "--path",
        default="../../fNIRS_Basler_recordings/recordings",
        help="Path to a single face_video.avi file OR a root recordings directory",
    )
    args = parser.parse_args()

    target = args.path
    if os.path.isfile(target):
        process_video(target)
    elif os.path.isdir(target):
        for root, _, files in os.walk(target):
            for f in files:
                if f == "face_video.avi":
                    process_video(os.path.join(root, f))
    else:
        print(f"Path not found: {target}")


if __name__ == "__main__":
    main()
