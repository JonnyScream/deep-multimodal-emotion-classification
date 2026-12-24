# Multimodal Synchronized Recorder (fNIRS + EEG + Basler 150fps)

A synchronized recording, post-processing, and quality-control visualization system for brain signals (**NIRx fNIRS** and **g.tec Unicorn EEG**) combined with high-speed facial video capture (**Basler 150fps** direct-to-disk streaming) and controlled video stimulus presentation.

---

## Prerequisites & Software Installation

### 1. NIRx Aurora (fNIRS Acquisition Software)
* **Required Version:** `Aurora_Install_2025.2.6`
* **Download & Install:**
  1. The `.exe` installer (`Aurora_Install_2025.2.6.exe`) can be downloaded at the following link: **[Download Aurora_Install_2025.2.6.exe](https://drive.google.com/file/d/1zoEsckky_Y4tLXFjO6es9Ej1V_vVKtpC/view?usp=drive_link)**
  2. Run `Aurora_Install_2025.2.6.exe` as Administrator and follow the setup wizard.
  3. Enable outbound LSL streaming of type `NIRS` (inbound LSL trigger configuration is **not** required).

### 2. Basler pylon Camera Software Suite
* **Required Version:** `Basler_pylon_26.10.1_Online`
* **Download & Install:**
  1. The online `.exe` installer (`Basler_pylon_26.10.1_Online.exe`) can be downloaded at the following link: **[Download Basler_pylon_26.10.1_Online.exe](https://drive.google.com/file/d/1wVwTSgeEtNGgsSFNTvchf2eAYmjLZkcz/view?usp=drive_link)**
  2. Run the installer and ensure USB3/GigE camera drivers are installed for `pypylon` communication.

### 3. g.tec Unicorn Suite (EEG Acquisition & LSL Streaming)
* **Required Version:** `Unicorn Suite 1.24.00 BETA 2621` *(required only if recording Unicorn EEG)*
* **Download & Install:**
  1. The installer (`Unicorn Suite 1.24.00 BETA 2621`) can be downloaded at the following link: **[Download Unicorn Suite 1.24.00 BETA 2621](https://drive.google.com/drive/folders/19NvklmQSqTz8awjzwJdx6WWqz4HvPoOm?usp=drive_link)**
  2. Install **Unicorn Recorder** and pair the **Unicorn Hybrid Black** headset via Bluetooth.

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

## Required Directory Structure & Stimulus Setup

1. **Extract `Finalvid.zip`:** Inside the `Experiments/` folder, extract `Finalvid.zip` into a subfolder named **`Finalvid/`** (e.g., right-click -> *"Extract to Finalvid\"*), because the CSV schedules reference paths as `Finalvid\<clip>.mp4`.
2. Ensure your working directory matches the layout and paths defined in `src/config.yaml`:

```text
project_dir/
├── src/                         # Code folder
│   ├── multimodal_recorder.py   # Main synchronized recording & stimulus presentation script
│   ├── convert_to_mp4.py        # Converts face_video.avi -> MP4 preview & RGB X_video_aligned.npy
│   ├── visualize_session.py     # Generates diagnostic PNG plots (requires convert_to_mp4.py first)
│   └── config.yaml              # Experiment and hardware configuration
├── Experiments/                 # Base folder defined in video_base_dir
│   ├── Speckle_1.csv            # Stimulus schedule files
│   ├── ...
│   ├── Speckle_6.csv
│   └── Finalvid/                # Extracted video clips referenced inside the CSV schedules
│       ├── dogtail.mp4
│       └── ...
└── environment.yml              # Conda dependencies file
```

### How Stimulus Presentation & Automatic Emotion Labeling Work
* When `stimuli.enabled: true` in `config.yaml`, `multimodal_recorder.py` parses `Speckle_1.csv`–`Speckle_6.csv` and verifies that all referenced `.mp4` files exist inside `Experiments/Finalvid/`.
* **Timeline Structure:** Starts with a `30s` initial baseline (`INITIAL_BASELINE`), plays the stimulus clips full-screen (`Subject_Stimulus` window), automatically inserts `12s` HRF rest periods (`inter_subblock_rest_sec`) between every 3-video emotion triplet (`Positive` -> `Neutral` -> `Disgust`), and inserts `15s` rest periods (`inter_block_rest_sec`) between blocks.
* **Automatic Emotion Labels:** Each clip is automatically mapped to `0=Rest`, `1=Positive`, `2=Neutral`, or `3=Disgust` and saved frame-by-frame in `y_aligned.npy` and `event_markers.csv`.

---

## Step-by-Step Pre-Experiment Preparation

### Step 1: Prepare & Focus the Basler Camera
1. Connect the Basler camera to your computer via USB3/GigE.
2. *(Recommended)* Open **Basler Pylon Viewer** briefly to verify lens focus and exposure/aperture on the participant's face.
3. **Close Basler Pylon Viewer completely** before running the Python script (only one application can access the camera stream at a time).

### Step 2: Configure & Start NIRx Aurora (fNIRS)
1. Power on the **NIRSport 2** device and launch **NIRx Aurora** (`v2025.2.6`).
2. Select your montage/configuration (e.g., `Standard_Prefrontal_8x8`) and connect to the device.
   * *Note:* Aurora broadcasts LSL automatically under `Data out stream name: Aurora` (`type='NIRS'`). No manual LSL checkbox or green trigger light is needed.
3. Place the cap on the participant and click **Optimize** (Signal Optimization) until channels turn **green**.
4. Click **Start** (or **Preview** / **Record** if you also want a `.snirf` backup) so live fNIRS signals are actively streaming on the Aurora screen.

### Step 3: Configure & Start Unicorn Recorder (EEG)
1. Power on the **Unicorn** unit and connect it via Bluetooth.
2. Open **Unicorn Recorder** (`Unicorn Suite 1.24.00 BETA 2621`):
   * In the **`Device`** tab, leave all eight `Digital Out 0–7` switches set to **`OFF`** (these are hardware TTL trigger outputs, not EEG channels).
   * In the **`Network`** tab, enable **`Processed Data LSL Output`** (and ensure the **50 Hz Notch filter** is enabled in signal processing settings to prevent power-line hum).
3. Click the **Play** button (top-left triangle) or open the **`Acquisition`** tab and verify that all 8 EEG channels (`Fz, C3, Cz, C4, Pz, PO7, Oz, PO8`) are streaming cleanly.

### Step 4: Review `src/config.yaml`
* Verify `video_base_dir` points to `./Experiments` (the script automatically resolves `./Experiments` whether launched from the project root or from inside `src/`).
* Optionally set `subject_id` in advance, or leave it blank (`""`) to enter it interactively at runtime.

---

## Running a Recording Session (Live Preview -> Recording)

1. From the **project root directory** inside the Conda environment, run:
   ```bash
   python src/multimodal_recorder.py --config src/config.yaml
   ```
2. Enter the **Subject ID** when prompted (if not set in `config.yaml`).
3. **Live Preview Mode (Zero Data Recorded Yet):**
   * Before recording begins, two interactive windows open immediately so you can verify the entire setup without polluting your dataset:
     1. **`Subject_Stimulus`:** Displays the **frozen first frame of the first video clip** full-screen on the participant's monitor to verify framing, lighting, and display alignment.
     2. **`Operator Preview`:** Displays the **live Basler camera feed** (upscaled to `640x480` for focus inspection) with a real-time green/orange HUD confirming active LSL signal reception from **fNIRS (Aurora)** and **Unicorn EEG**.
   * No frames or sensor samples are saved to disk or RAM during this preview stage.
4. **Start Experiment & Background Recording:**
   * Once focus and live fNIRS/EEG indicators are green, press **`ENTER` in the terminal** (or **`SPACE` / `ENTER`** while focused on `Operator Preview`).
   * The system flushes pre-start buffers, immediately begins synchronized background recording across all modalities (saving clean frames without the HUD overlay), and starts playing the stimulus timeline and video clips.
5. **Manual Abort:** Press `Q` or `ESC` while focused on the `Operator Preview` window to safely stop the recording and save all data collected up to that point.

---

## Post-Processing & Visualization (Required Execution Order)

Because `multimodal_recorder.py` streams raw video directly to disk (`face_video.avi` in lossless FFV1 format) to avoid exhausting RAM at 150 FPS, you **must run `convert_to_mp4.py` before running `visualize_session.py`**:

### Step 1: Convert `face_video.avi` to MP4 & `X_video_aligned.npy`
Run `convert_to_mp4.py` (works on either a single `.avi` file or an entire recordings root folder):
```bash
# Convert all sessions under the default recordings directory:
python src/convert_to_mp4.py

# Or convert a single session video file:
python src/convert_to_mp4.py --path "../../fNIRS_Basler_recordings/recordings/<session_folder>/face_video.avi"
```
This creates two files inside the session directory without modifying `face_video.avi`:
* `face_video_preview.mp4` — Standard MP4 video playable in Windows Media Player.
* `X_video_aligned.npy` — Memory-mapped RGB `uint8` tensor `(N, H, W, 3)` required by `visualize_session.py` and PyTorch training.

### Step 2: Generate Diagnostic Plots (`visualize_session.py`)
Once `X_video_aligned.npy` has been generated, run:
```bash
# Auto-select the latest recorded session:
python src/visualize_session.py

# Or specify a specific session folder:
python src/visualize_session.py --session_dir "../../fNIRS_Basler_recordings/recordings/<session_folder>"
```
This saves four PNG diagnostic plots inside `<session_dir>/outputs/`:
* `01_sync_and_jitter.png` — Camera FPS stability and fNIRS sample age/lag.
* `02_fnirs_signals.png` — Z-score normalized fNIRS channels over time.
* `03_eeg_signals_and_psd.png` — All 8 Unicorn EEG channels and Power Spectral Density (PSD) to verify Alpha band (`8–12 Hz`) and `50 Hz` line-noise filtering.
* `04_multimodal_dashboard.png` — Unified timeline aligning 5 sampled RGB video frames with fNIRS and EEG activity.

---

## Output Files

At the end of the pipeline, `<base_output_dir>/<subject_id>_<YYYYMMDD_HHMMSS>/` contains:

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
| `outputs/*.png` | `visualize_session.py` | Diagnostic synchronization, fNIRS, EEG PSD, and multimodal dashboard plots. |
