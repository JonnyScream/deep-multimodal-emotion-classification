import argparse
import os
import cv2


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

    print(f"[Converting] {avi_path} ({total_frames} frames @ {fps:.1f} FPS) -> {mp4_path}")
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


def main():
    parser = argparse.ArgumentParser(description="Convert FFV1 AVI recordings to playable MP4")
    parser.add_argument(
        "--path",
        default="../../fNIRS_Basler_recordings/recordings",
        help="Path to a single face_video.avi file OR a root recordings directory",
    )
    args = parser.parse_args()

    target = args.path
    if os.path.isfile(target):
        convert_avi_to_mp4(target)
    elif os.path.isdir(target):
        for root, _, files in os.walk(target):
            for f in files:
                if f == "face_video.avi":
                    convert_avi_to_mp4(os.path.join(root, f))
    else:
        print(f"Path not found: {target}")


if __name__ == "__main__":
    main()
