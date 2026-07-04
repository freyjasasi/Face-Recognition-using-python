# Face Recognition Attendance using Python

A PyQt5 desktop application that takes attendance with face recognition:
it detects faces with an OpenCV Haar cascade, trains an LBPH recognizer on
captured face samples, matches faces against a SQLite student database,
writes an attendance report, and can email the report.

## Requirements

- Python 3.7+
- A webcam
- Dependencies from `requirements.txt`:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> Note: `opencv-contrib-python` (not plain `opencv-python`) is required
> because the LBPH face recognizer lives in the `cv2.face` contrib module.

## Running

```bash
python Final_Application.py
```

The SQLite database (`Facebase.db`) and its `students` table are created
automatically on first start.

Workflow (buttons in the GUI, in order):

1. **Detect** – live camera preview with face detection (press `c` in the
   video window to close it).
2. **Dataset Creater** – prompts for a student ID and name, then captures
   face samples into `dataSet/`.
3. **Training data** – trains the LBPH recognizer on the dataset and saves
   the model to `recognizer/trainingData.yml`.
4. **Recognize** – recognizes faces from the camera, marks matched students
   present, and appends a timestamped report to `Attendance/attendance.txt`
   (press `c` to stop).
5. **Mail** – emails the attendance report (requires mail configuration
   below).

## Configuration

All settings are environment variables with sensible defaults:

| Variable | Default | Purpose |
| --- | --- | --- |
| `FACEBASE_DB` | `Facebase.db` | SQLite database path |
| `DATASET_DIR` | `dataSet` | Where face samples are stored |
| `RECOGNIZER_DIR` | `recognizer` | Where the trained model is saved |
| `ATTENDANCE_DIR` | `Attendance` | Where the attendance report is written |
| `CAMERA_INDEX` | `0` | OpenCV camera index |
| `SAMPLE_COUNT` | `100` | Face samples captured per student |
| `RECOGNITION_THRESHOLD` | `55` | Max LBPH distance accepted as a match |
| `LOG_LEVEL` | `INFO` | Logging verbosity |

### Mail settings

Credentials are never stored in the code. Set these before using the
**Mail** button:

| Variable | Default | Purpose |
| --- | --- | --- |
| `SMTP_USERNAME` | *(required)* | SMTP login |
| `SMTP_PASSWORD` | *(required)* | SMTP password (for Gmail, use an [app password](https://support.google.com/accounts/answer/185833)) |
| `MAIL_TO` | *(required)* | Recipient address |
| `MAIL_FROM` | `SMTP_USERNAME` | Sender address |
| `SMTP_HOST` | `smtp.gmail.com` | SMTP server |
| `SMTP_PORT` | `587` | SMTP port (STARTTLS) |
