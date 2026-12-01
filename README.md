# Multimodal Synchronized Recorder (fNIRS + EEG + Basler 150fps)

מערכת להקלטה מסונכרנת של אותות מוחיים (NIRx fNIRS ו-g.tec Unicorn EEG) יחד עם צילום פנים מהיר (Basler 150fps) והצגת גירויי וידאו מבוקרים.

---

## דרישות מקדימות (חומרה ותוכנה חיצונית)

לפני הרצת הסקריפט, יש לוודא שהתוכנות הבאות מותקנות במחשב:
1. **Basler Pylon Camera Software Suite:** להורדה מאתר Basler (נדרש עבור דרייברים וזיהוי מצלמת USB3/GigE).
2. **NIRx Aurora:** תוכנת ההקלטה של ה-fNIRS (יש להפעיל הזרמת LSL מסוג `NIRS` וקליטת טריגרים).
3. **Unicorn Suite + UnicornLSL:** תוכנת ההזרמה של כובע ה-EEG (יש להפעיל הזרמת LSL מסוג `EEG`).

---

## התקנת סביבת Conda

1. פתח טרמינל (או Anaconda Prompt) בתיקיית הפרויקט שבה נמצא הקובץ `environment.yml`.
2. צור את הסביבה והפעל אותה:
   ```bash
   conda env create -f environment.yml
   conda activate multimodal-recorder
   ```
3. אמת שחיבור המצלמה ו-LSL תקינים:
   ```bash
   python -c "from pypylon import pylon; import pylsl; print('Environment OK!')"
   ```

---

## מבנה תיקיות נדרש

ודא שתיקיית העבודה כוללת את הקבצים הבאים (בהתאם לנתיבים ב-`config.yaml`):
```text
project_dir/
├── recorder.py              # סקריפט ההקלטה הראשי
├── config.yaml              # קובץ הגדרות הניסוי
├── environment.yml          # קובץ תלויות Conda
├── Speckle_1.csv            # קובצי תזמון גירויים
├── ...
├── Speckle_6.csv
└── <videos_folder>/         # תיקיית סרטוני הגירוי (מוגדרת ב-video_base_dir)
```

---

## הכנות לפני הרצת ניסוי

1. **חומרה:** חבר את מצלמת ה-Basler, את מערכת ה-NIRx ואת משדר ה-Unicorn EEG.
2. **זרמי LSL:**
   * הפעל את **UnicornLSL** וודא שהזרם פעיל.
   * הפעל את **Aurora**, בצע כיול (Calibration), וודא שזרם ה-`NIRS` משודר ושערוץ הטריגרים (LSL Marker Input) פעיל וירוק.
3. **הגדרות (`config.yaml`):**
   * עדכן את `video_base_dir` לנתיב שבו נמצאים סרטוני הגירוי.
   * ניתן להזין `subject_id` מראש או להשאיר ריק כדי להזין בזמן ההרצה.

---

## הרצת ההקלטה

1. הפעל את הסקריפט מתוך סביבת ה-Conda:
   ```bash
   python recorder.py --config config.yaml
   ```
2. הזן **Subject ID** כאשר תתבקש.
3. הסקריפט יתחבר אוטומטית לזרמי ה-LSL של fNIRS ו-EEG ויאתחל את המצלמה.
4. כאשר תופיע ההודעה:
   `>>> Verify Aurora Trigger Stream is GREEN, then press ENTER to start <<<`
   ודא ש-Aurora מוכנה ולחץ **ENTER** לתחילת הניסוי.
5. **עצירת חירום:** לחיצה על `Q` או `ESC` בחלון התצוגה המקדימה (`Operator Preview`) תעצור את ההקלטה ותשמור את כל המידע שנאסף עד לאותו רגע.

---

## קובצי פלט (Outputs)

בסיום הניסוי תיווצר תיקייה תחת `base_output_dir` בפורמט `<subject_id>_<YYYYMMDD_HHMMSS>` ובה:

| שם הקובץ | תיאור |
| :--- | :--- |
| `face_video.avi` | הקלטת וידאו מלאה ב-150fps (קידוד FFV1/MJPG). |
| `event_markers.csv` | לוג מדויק של כל האירועים, חותמות זמן LSL ותוויות הרגש. |
| `X_fnirs_aligned.npy` | דגימות fNIRS מסונכרנות לכל פריים של המצלמה. |
| `y_aligned.npy` | תווית הרגש (`0=Rest, 1=Positive, 2=Neutral, 3=Disgust`) לכל פריים. |
| `X_eeg_raw.npy` | דגימות EEG גולמיות (8 ערוצים ב-250Hz) + `eeg_timestamps.npy`. |
| `X_fnirs_windows.npy` | חלונות אימון מנורמלים (Z-score) של fNIRS מוכנים ל-PyTorch. |
| `X_eeg_windows.npy` | חלונות אימון מסונכרנים ומנורמלים של EEG. |
| `y_windows.npy` | תוויות הרוב (Majority Vote) עבור כל חלון אימון. |
| `session_config.yml` | גיבוי של קובץ ההגדרות ששימש בהקלטה הספציפית. |
