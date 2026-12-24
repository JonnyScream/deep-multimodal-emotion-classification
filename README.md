# Multimodal Synchronized Recorder & Deep Emotion Classification

An end-to-end research framework for synchronized multimodal brain-and-face data acquisition (**NIRx fNIRS**, **g.tec Unicorn EEG**, and **Basler 150fps Laser Speckle Camera**) paired with a modular PyTorch pipeline for deep multimodal emotion classification (`Rest`, `Positive`, `Neutral`, `Disgust`).

---

## Repository Structure

```text
project_dir/
├── Data acquisition/            # Synchronized recording, post-processing & QC tools
│   ├── multimodal_recorder.py   # Main synchronized recording & stimulus presentation script
│   ├── convert_to_mp4.py        # Converts face_video.avi -> MP4 preview & RGB X_video_aligned.npy
│   ├── visualize_session.py     # Generates diagnostic PNG plots (requires convert_to_mp4.py first)
│   └── config.yaml              # Experiment and hardware configuration
├── Experiments/                 # Stimulus base folder (defined in video_base_dir)
│   ├── Speckle_1.csv            # Stimulus schedule files (Speckle_1.csv – Speckle_6.csv)
│   ├── ...
│   └── Finalvid/                # Extracted video clips referenced inside the CSV schedules
│       ├── dogtail.mp4
│       └── ...
├── configs/                     # YAML configurations for model training and data auditing
├── src/                         # PyTorch deep learning framework
│   ├── data/                    # Preprocessing, windowing, and PyTorch dataset
│   ├── models/                  # Backbone encoders and cross-modal fusion modules
│   ├── evaluation/              # Metrics and quality audit logic
│   ├── training/                # Trainer class and utility functions
│   └── inference/               # Predictor class for production use
├── scripts/                     # CLI entrypoints for auditing, training, and evaluation
├── environment.yml              # Conda dependencies file
└── requirements.txt             # Pip dependencies file
```

---

# Part 1: Hardware & Software Prerequisites

### 1. NIRx Aurora (fNIRS Acquisition Software)
* **Required Version:** `Aurora_Install_2025.2.6`
* **Download & Install:**
  1. Download `Aurora_Install_2025.2.6.exe`: **[Download Aurora_Install_2025.2.6.exe](https://drive.google.com/file/d/1zoEsckky_Y4tLXFjO6es9Ej1V_vVKtpC/view?usp=drive_link)**
  2. Run the installer as Administrator and follow the setup wizard.
  3. Enable outbound LSL streaming of type `NIRS` (inbound LSL trigger configuration is **not** required).

### 2. Basler pylon Camera Software Suite
* **Required Version:** `Basler_pylon_26.10.1_Online`
* **Download & Install:**
  1. Download `Basler_pylon_26.10.1_Online.exe`: **[Download Basler_pylon_26.10.1_Online.exe](https://drive.google.com/file/d/1wVwTSgeEtNGgsSFNTvchf2eAYmjLZkcz/view?usp=drive_link)**
  2. Run the installer and ensure USB3/GigE camera drivers are installed for `pypylon` communication.

### 3. g.tec Unicorn Suite (EEG Acquisition & LSL Streaming)
* **Required Version:** `Unicorn Suite 1.24.00 BETA 2621` *(required only if recording Unicorn EEG)*
* **Download & Install:**
  1. Download the installer: **[Download Unicorn Suite 1.24.00 BETA 2621](https://drive.google.com/drive/folders/19NvklmQSqTz8awjzwJdx6WWqz4HvPoOm?usp=drive_link)**
  2. Install **Unicorn Recorder** and pair the **Unicorn Hybrid Black** headset via Bluetooth.

### 4. Python Environment Setup
1. Open a terminal (or Anaconda Prompt) in the project root directory:
   ```bash
   conda env create -f environment.yml
   conda activate emotion-classification
   # Or install via pip if using an existing environment:
   pip install -r requirements.txt
   ```
2. Verify that the camera drivers and LSL bindings are working properly:
   ```bash
   python -c "from pypylon import pylon; import pylsl; print('Environment OK!')"
   ```

---

# Part 2: Data Acquisition & Post-Processing

### Stimulus Setup
1. **Extract `Finalvid.zip`:** Inside the `Experiments/` folder, extract `Finalvid.zip` into a subfolder named **`Finalvid/`** (e.g., right-click -> *"Extract to Finalvid\"*), as the CSV schedules reference paths as `Finalvid\<clip>.mp4`.
2. **Timeline & Automatic Emotion Labeling:**
   * When `stimuli.enabled: true` in `Data acquisition/config.yaml`, `multimodal_recorder.py` parses `Speckle_1.csv`–`Speckle_6.csv` and verifies that all referenced `.mp4` files exist inside `Experiments/Finalvid/`.
   * Starts with a `30s` initial baseline (`INITIAL_BASELINE`), plays stimulus clips full-screen (`Subject_Stimulus` window), inserts `12s` HRF rest periods (`inter_subblock_rest_sec`) between every 3-video emotion triplet (`Positive` -> `Neutral` -> `Disgust`), and inserts `15s` rest periods (`inter_block_rest_sec`) between blocks.
   * Each clip is automatically mapped to `0=Rest`, `1=Positive`, `2=Neutral`, or `3=Disgust` and saved frame-by-frame in `y_aligned.npy` and `event_markers.csv`.

### Step-by-Step Pre-Experiment Preparation
1. **Prepare & Focus the Basler Camera:**
   * Connect the Basler camera via USB3/GigE and open **Basler Pylon Viewer** briefly to verify lens focus and exposure/aperture.
   * **Close Basler Pylon Viewer completely** before running the Python script (only one application can access the camera stream at a time).
2. **Configure & Start NIRx Aurora (fNIRS):**
   * Power on the **NIRSport 2** device, launch **NIRx Aurora** (`v2025.2.6`), select your montage (e.g., `Standard_Prefrontal_8x8`), and connect. *(Aurora broadcasts LSL automatically under `Data out stream name: Aurora`, `type='NIRS'`).*
   * Place the cap on the participant, click **Optimize** until channels turn **green**, and click **Start** (or **Preview** / **Record**).
3. **Configure & Start Unicorn Recorder (EEG):**
   * Power on the **Unicorn** unit, connect via Bluetooth, and open **Unicorn Recorder**.
   * In the **`Device`** tab, leave all eight `Digital Out 0–7` switches set to **`OFF`**.
   * In the **`Network`** tab, enable **`Processed Data LSL Output`** (and ensure the **50 Hz Notch filter** is enabled).
   * Click **Play** (or open **`Acquisition`**) and verify that all 8 EEG channels (`Fz, C3, Cz, C4, Pz, PO7, Oz, PO8`) are streaming cleanly.
4. **Review `Data acquisition/config.yaml`:**
   * Verify `video_base_dir` points to `./Experiments` (or `../Experiments` if launching directly from inside `Data acquisition/`).
   * Optionally set `subject_id` in advance, or leave it blank (`""`) to enter it interactively at runtime.

### Running a Recording Session
1. From the **project root directory**, run:
   ```bash
   python "Data acquisition/multimodal_recorder.py" --config "Data acquisition/config.yaml"
   ```
2. Enter the **Subject ID** when prompted (if not set in `config.yaml`).
3. **Live Preview Mode (Zero Data Recorded Yet):**
   * **`Subject_Stimulus`:** Displays the frozen first frame of the first video clip full-screen on the participant's monitor.
   * **`Operator Preview`:** Displays the live Basler camera feed (`640x480`) with a real-time green/orange HUD confirming active LSL signal reception from **fNIRS (Aurora)** and **Unicorn EEG**.
4. **Start & Abort Controls:**
   * Press **`ENTER` in the terminal** (or **`SPACE` / `ENTER`** while focused on `Operator Preview`) to flush buffers and start synchronized recording.
   * Press **`Q` or `ESC`** while focused on `Operator Preview` to safely abort and save all data collected up to that point.

### Post-Processing & Visualization (Required Execution Order)
Because `multimodal_recorder.py` streams raw video directly to disk (`face_video.avi` in lossless FFV1 format) to avoid exhausting RAM at 150 FPS, you **must run `convert_to_mp4.py` before running `visualize_session.py`**:

1. **Convert `face_video.avi` to MP4 & `X_video_aligned.npy`:**
   ```bash
   # Convert all sessions under the default recordings directory:
   python "Data acquisition/convert_to_mp4.py"

   # Or convert a single session video file:
   python "Data acquisition/convert_to_mp4.py" --path "../../fNIRS_Basler_recordings/recordings/<session_folder>/face_video.avi"
   ```
2. **Generate Diagnostic Plots (`visualize_session.py`):**
   ```bash
   # Auto-select the latest recorded session:
   python "Data acquisition/visualize_session.py"

   # Or specify a specific session folder:
   python "Data acquisition/visualize_session.py" --session_dir "../../fNIRS_Basler_recordings/recordings/<session_folder>"
   ```

### Recorded Session Output Files
Each session saves the following files inside `<base_output_dir>/<subject_id>_<YYYYMMDD_HHMMSS>/`:

| File Name | Generated By | Description |
| :--- | :--- | :--- |
| `face_video.avi` | `multimodal_recorder.py` | Full 150fps facial video streamed directly to disk (FFV1 lossless / MJPG fallback). |
| `face_video_preview.mp4` | `convert_to_mp4.py` | Playable MP4 copy for quick visual inspection in Windows Media Player. |
| `X_video_aligned.npy` | `convert_to_mp4.py` | RGB `uint8` video array `(N, H, W, 3)` aligned 1-to-1 with fNIRS samples. |
| `event_markers.csv` | `multimodal_recorder.py` | Timestamped log of all stimulus blocks, rest periods, LSL clocks, and emotion labels. |
| `X_fnirs_aligned.npy` | `multimodal_recorder.py` | fNIRS samples aligned to each captured camera frame. |
| `y_aligned.npy` | `multimodal_recorder.py` | Frame-level emotion labels (`0=Rest`, `1=Positive`, `2=Neutral`, `3=Disgust`). |
| `frame_timestamps.npy` | `multimodal_recorder.py` | LSL clock timestamps for every captured camera frame. |
| `fnirs_timestamps.npy` | `multimodal_recorder.py` | LSL clock timestamps for the aligned fNIRS samples. |
| `X_eeg_raw.npy` | `multimodal_recorder.py` | Raw high-rate EEG samples (8 channels at 250Hz) + `eeg_timestamps.npy`. |
| `X_fnirs_windows.npy` | `multimodal_recorder.py` | Z-score normalized fNIRS training windows formatted for PyTorch. |
| `X_eeg_windows.npy` | `multimodal_recorder.py` | Time-aligned, Z-score normalized EEG training windows. |
| `y_windows.npy` | `multimodal_recorder.py` | Majority-vote emotion labels for each training window. |
| `session_config.yml` | `multimodal_recorder.py` | Exact snapshot of the YAML configuration used during the session. |
| `outputs/*.png` | `visualize_session.py` | Diagnostic sync jitter, fNIRS, EEG PSD, and multimodal dashboard plots. |

---

# Part 3: Deep Multimodal Emotion Classification

### Core Model Features
* **Dynamic Modality Selection:** Configure active modalities (Basler video/blood-flow maps, Unicorn EEG, NIRx fNIRS) via `configs/base_config.yaml`.
* **Cross-Modal Attention Fusion:** Robustly aligns modalities with learnable embeddings and modality dropout.
* **HRF Lag Support:** Handles fNIRS hemodynamic delay (`+4.0s` default).
* **Subject-Independent Validation:** Enforces Leave-One-Subject-Out (LOSO) cross-validation.
* **Data Quality Audit:** Built-in diagnostics for sync jitter, SNR, and baseline separability.

### Training & Evaluation Usage
1. **Data Quality Audit:**
   Before training, run the audit to check session health and SNR:
   ```bash
   python scripts/run_data_audit.py --config configs/audit_config.yaml
   ```

2. **Training:**
   Train a model using Leave-One-Subject-Out (LOSO) validation:
   ```bash
   python scripts/train.py --config configs/base_config.yaml --val_subject S001
   ```

3. **Evaluation:**
   Evaluate a trained model on a specific subject:
   ```bash
   python scripts/evaluate.py --checkpoint outputs/best_model.pt --val_subject S001
   ```

---

## License
MIT
