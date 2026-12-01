# Multimodal Synchronized Recorder (fNIRS + EEG + Basler 150fps)

A synchronized recording system for brain signals (**NIRx fNIRS** and **g.tec Unicorn EEG**) combined with high-speed facial video capture (**Basler 150fps** direct-to-disk streaming) and controlled video stimulus presentation.

---

## Prerequisites (Hardware & External Software)

Before running the script, ensure the following software packages are installed and configured:
1. **Basler Pylon Camera Software Suite:** Download from the Basler website (required for USB3/GigE camera drivers and `pypylon` communication).
2. **NIRx Aurora:** fNIRS acquisition software (enable outbound LSL streaming of type `NIRS`; inbound LSL trigger configuration is **not** required).
3. **Unicorn Suite + UnicornLSL:** EEG streaming software for the g.tec Unicorn Hybrid Black headset (enable outbound LSL streaming of type `EEG`).

---

## Conda Environment Setup

1. Open a terminal (or Anaconda Prompt) in the project directory containing `environment.yml`.
2. Create and activate the environment:
   ```bash
   conda env create -f environment.yml
   conda activate multimodal-recorder
   ```
3. Verify that the camera drivers and LSL bindings are working properly:
   ```bash
   python -c "from pypylon import pylon; import pylsl; print('Environment OK!')"
   ```

---

## Required Directory Structure

Ensure your working directory matches the layout and paths defined in `config.yaml`:
```text
project_dir/
├── src/                         # Code folder 
    ├── multimodal_recorder.py   # Main synchronized recording script
    ├── config.yaml              # Experiment and hardware configuration
├── Experiments/                 # Base folder defined in video_base_dir
    ├── Speckle_1.csv            # Stimulus schedule files
    ├── ...
    ├── Speckle_6.csv
    └── <stimulus_videos>/       # Video files referenced inside the CSV schedules
└── environment.yml              # Conda dependencies file
```

---

## Pre-Experiment Preparation

1. **Hardware:** Connect the Basler camera, NIRx fNIRS system, and Unicorn EEG transmitter.
2. **LSL Streams:**
   * Launch **UnicornLSL** and verify that the `EEG` stream is actively broadcasting.
   * Launch **Aurora**, perform signal calibration, and start streaming the `NIRS` LSL output. *(Note: Synchronization is handled automatically via LSL timestamps once the first `NIRS` sample arrives—no green trigger indicator in Aurora is needed).*
3. **Configuration (`config.yaml`):**
   * Verify `video_base_dir` points to `./Experiments` (or your stimulus folder).
   * Optionally set `subject_id` in advance, or leave it blank (`""`) to enter it interactively at runtime.

---

## Running a Recording Session

1. Run the recorder script inside the Conda environment:
   ```bash
   python multimodal_recorder.py --config config.yaml
   ```
2. Enter the **Subject ID** when prompted (if not set in `config.yaml`).
3. The script will automatically connect to the `NIRS` and `EEG` LSL streams and initialize the Basler camera at 150 FPS.
4. When prompted:
   ```text
   >>> Press ENTER to start synchronized recording (Video + fNIRS + Unicorn EEG) <<<
   ```
   Press **ENTER**. The script will automatically wait for the first live fNIRS sample from Aurora before starting the stimulus timeline and recording data.
5. **Manual Abort:** Press `Q` or `ESC` while focused on the `Operator Preview` window to safely stop the recording and save all data collected up to that point.

---

## Output Files

At the end of each session, a timestamped folder (`<subject_id>_<YYYYMMDD_HHMMSS>`) is created under `base_output_dir` containing:

| File Name | Description |
| :--- | :--- |
| `face_video.avi` | Full 150fps facial video streamed directly to disk (FFV1 lossless / MJPG fallback). |
| `event_markers.csv` | Timestamped log of all stimulus blocks, rest periods, LSL clocks, and emotion labels. |
| `X_fnirs_aligned.npy` | fNIRS samples aligned to each captured camera frame. |
| `y_aligned.npy` | Frame-level emotion labels (`0=Rest`, `1=Positive`, `2=Neutral`, `3=Disgust`). |
| `frame_timestamps.npy` | LSL clock timestamps for every captured camera frame. |
| `fnirs_timestamps.npy` | LSL clock timestamps for the aligned fNIRS samples. |
| `X_eeg_raw.npy` | Raw high-rate EEG samples (8 channels at 250Hz) + `eeg_timestamps.npy`. |
| `X_fnirs_windows.npy` | Z-score normalized fNIRS training windows formatted for PyTorch. |
| `X_eeg_windows.npy` | Time-aligned, Z-score normalized EEG training windows. |
| `y_windows.npy` | Majority-vote emotion labels for each training window. |
| `session_config.yml` | Exact snapshot of the YAML configuration used during the session. |

*(A **Synchronization & Jitter Audit** report is also printed to the console at the end of every recording to verify camera FPS stability, fNIRS sync lag, and EEG sampling rates.)*
