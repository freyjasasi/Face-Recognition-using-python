"""Face-recognition attendance application.

A PyQt5 GUI wrapping OpenCV face detection/recognition with a SQLite
student database. Workflow: detect faces -> capture a dataset ->
train the recognizer -> recognize faces (records attendance) ->
email the attendance report.

Configuration is taken from environment variables (see README.md).
"""

import logging
import os
import smtplib
import sqlite3
import sys
from contextlib import closing
from datetime import datetime
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import cv2
import numpy as np
from PIL import Image
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtWidgets import QApplication, QInputDialog, QMessageBox

logging.basicConfig(
    level=os.environ.get("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("face_attendance")

# --- Configuration (overridable via environment variables) ---
DB_PATH = os.environ.get("FACEBASE_DB", "Facebase.db")
DATASET_DIR = os.environ.get("DATASET_DIR", "dataSet")
RECOGNIZER_DIR = os.environ.get("RECOGNIZER_DIR", "recognizer")
TRAINING_DATA_PATH = os.path.join(RECOGNIZER_DIR, "trainingData.yml")
ATTENDANCE_DIR = os.environ.get("ATTENDANCE_DIR", "Attendance")
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.txt")
CAMERA_INDEX = int(os.environ.get("CAMERA_INDEX", "0"))
SAMPLE_COUNT = int(os.environ.get("SAMPLE_COUNT", "100"))
# LBPH distance below which a prediction is accepted as a match.
RECOGNITION_THRESHOLD = float(os.environ.get("RECOGNITION_THRESHOLD", "55"))
QUIT_KEY = "c"  # key that closes the OpenCV preview windows


# --- Database helpers (parameterized queries only) ---

def init_db():
    """Create the students table if the database is new."""
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS students (
                ID INTEGER PRIMARY KEY,
                Name TEXT NOT NULL,
                Rollno TEXT,
                presentORnot INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        conn.commit()


def insert_or_update_student(student_id, name):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        exists = conn.execute(
            "SELECT 1 FROM students WHERE ID = ?", (student_id,)
        ).fetchone()
        if exists:
            conn.execute(
                "UPDATE students SET Name = ? WHERE ID = ?", (name, student_id)
            )
        else:
            conn.execute(
                "INSERT INTO students (ID, Name) VALUES (?, ?)",
                (student_id, name),
            )
        conn.commit()


def get_profile(student_id):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return conn.execute(
            "SELECT ID, Name, Rollno, presentORnot FROM students WHERE ID = ?",
            (student_id,),
        ).fetchone()


def mark_present(student_id):
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute(
            "UPDATE students SET presentORnot = 1 WHERE ID = ?", (student_id,)
        )
        conn.commit()


def get_present_students():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        return conn.execute(
            "SELECT ID, Name, Rollno FROM students WHERE presentORnot = 1"
        ).fetchall()


def reset_attendance():
    with closing(sqlite3.connect(DB_PATH)) as conn:
        conn.execute("UPDATE students SET presentORnot = 0")
        conn.commit()


# --- OpenCV helpers ---

def load_face_cascade():
    cascade_path = os.path.join(
        cv2.data.haarcascades, "haarcascade_frontalface_default.xml"
    )
    cascade = cv2.CascadeClassifier(cascade_path)
    if cascade.empty():
        raise RuntimeError(
            "Could not load the Haar cascade from %r" % cascade_path
        )
    return cascade


def open_camera():
    cam = cv2.VideoCapture(CAMERA_INDEX)
    if not cam.isOpened():
        raise RuntimeError(
            "Could not open camera %d. Check that a webcam is connected "
            "and not in use by another application." % CAMERA_INDEX
        )
    return cam


def create_recognizer():
    face_module = getattr(cv2, "face", None)
    if face_module is None or not hasattr(face_module, "LBPHFaceRecognizer_create"):
        raise RuntimeError(
            "cv2.face is unavailable. Install the 'opencv-contrib-python' "
            "package (not plain 'opencv-python')."
        )
    return face_module.LBPHFaceRecognizer_create()


class Ui_MainWindow(object):
    def setupUi(self, MainWindow):
        MainWindow.setObjectName("MainWindow")
        MainWindow.resize(548, 218)
        self.main_window = MainWindow
        self.centralwidget = QtWidgets.QWidget(MainWindow)
        self.centralwidget.setObjectName("centralwidget")
        self.calendarWidget = QtWidgets.QCalendarWidget(self.centralwidget)
        self.calendarWidget.setGeometry(QtCore.QRect(280, 0, 272, 149))
        self.calendarWidget.setObjectName("calendarWidget")
        self.label = QtWidgets.QLabel(self.centralwidget)
        self.label.setGeometry(QtCore.QRect(0, 0, 261, 16))
        self.label.setFrameShape(QtWidgets.QFrame.Panel)

        self.label.setObjectName("label")
        self.label_2 = QtWidgets.QLabel(self.centralwidget)
        self.label_2.setGeometry(QtCore.QRect(0, 30, 111, 16))
        self.label_2.setObjectName("label_2")
        self.pushButton = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton.setGeometry(QtCore.QRect(160, 30, 111, 22))
        self.pushButton.setObjectName("pushButton")

        self.pushButton.clicked.connect(self._guarded(self.detect))

        self.label_3 = QtWidgets.QLabel(self.centralwidget)
        self.label_3.setGeometry(QtCore.QRect(0, 60, 151, 16))
        self.label_3.setObjectName("label_3")
        self.pushButton_2 = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton_2.setGeometry(QtCore.QRect(160, 60, 111, 22))
        self.pushButton_2.setObjectName("pushButton_2")

        self.pushButton_2.clicked.connect(self._guarded(self.dataset))

        self.label_4 = QtWidgets.QLabel(self.centralwidget)
        self.label_4.setGeometry(QtCore.QRect(0, 90, 141, 16))
        self.label_4.setObjectName("label_4")
        self.pushButton_3 = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton_3.setGeometry(QtCore.QRect(160, 90, 111, 22))
        self.pushButton_3.setObjectName("pushButton_3")

        self.pushButton_3.clicked.connect(self._guarded(self.train))

        self.label_5 = QtWidgets.QLabel(self.centralwidget)
        self.label_5.setGeometry(QtCore.QRect(0, 120, 141, 16))
        self.label_5.setObjectName("label_5")
        self.pushButton_4 = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton_4.setGeometry(QtCore.QRect(160, 120, 111, 22))
        self.pushButton_4.setObjectName("pushButton_4")

        self.pushButton_4.clicked.connect(self._guarded(self.recognize))

        self.label_6 = QtWidgets.QLabel(self.centralwidget)
        self.label_6.setGeometry(QtCore.QRect(0, 150, 141, 16))
        self.label_6.setObjectName("label_6")
        self.pushButton_5 = QtWidgets.QPushButton(self.centralwidget)
        self.pushButton_5.setGeometry(QtCore.QRect(160, 150, 111, 22))
        self.pushButton_5.setObjectName("pushButton_5")

        self.pushButton_5.clicked.connect(self._guarded(self.send_mail))

        MainWindow.setCentralWidget(self.centralwidget)
        self.menubar = QtWidgets.QMenuBar(MainWindow)
        self.menubar.setGeometry(QtCore.QRect(0, 0, 548, 19))
        self.menubar.setObjectName("menubar")
        self.menuFile = QtWidgets.QMenu(self.menubar)
        self.menuFile.setObjectName("menuFile")
        MainWindow.setMenuBar(self.menubar)
        self.statusbar = QtWidgets.QStatusBar(MainWindow)
        self.statusbar.setObjectName("statusbar")
        MainWindow.setStatusBar(self.statusbar)
        self.actionExit = QtWidgets.QAction(MainWindow)
        self.actionExit.triggered.connect(QApplication.quit)
        self.actionExit.setObjectName("actionExit")
        self.menuFile.addAction(self.actionExit)
        self.menubar.addAction(self.menuFile.menuAction())

        self.retranslateUi(MainWindow)
        QtCore.QMetaObject.connectSlotsByName(MainWindow)

    def _guarded(self, handler):
        """Wrap a button handler so failures surface in a dialog
        instead of crashing the application."""

        def run():
            try:
                handler()
            except Exception as exc:
                logger.exception("%s failed", handler.__name__)
                cv2.destroyAllWindows()
                QMessageBox.critical(
                    self.main_window, "Error", str(exc)
                )

        return run

    def detect(self):
        """Live face detection preview (no recognition)."""
        logger.info("Starting face detection preview")
        face_cascade = load_face_cascade()
        cam = open_camera()
        try:
            while True:
                ret, img = cam.read()
                if not ret:
                    raise RuntimeError("Failed to read a frame from the camera.")
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)

                for (x, y, w, h) in faces:
                    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                cv2.imshow("Face detection (press '%s' to quit)" % QUIT_KEY, img)

                if cv2.waitKey(30) & 0xFF == ord(QUIT_KEY):
                    break
        finally:
            cam.release()
            cv2.destroyAllWindows()
        logger.info("Face detection preview ended")

    def dataset(self):
        """Capture face samples for one student and store them on disk."""
        student_id, ok = QInputDialog.getInt(
            self.main_window, "Dataset", "Enter user ID:", min=1
        )
        if not ok:
            return
        name, ok = QInputDialog.getText(
            self.main_window, "Dataset", "Enter name:"
        )
        name = name.strip()
        if not ok or not name:
            return

        insert_or_update_student(student_id, name)
        os.makedirs(DATASET_DIR, exist_ok=True)

        face_cascade = load_face_cascade()
        cam = open_camera()
        sample_no = 0
        logger.info(
            "Capturing %d samples for ID %d (%s)", SAMPLE_COUNT, student_id, name
        )
        try:
            while sample_no < SAMPLE_COUNT:
                ret, img = cam.read()
                if not ret:
                    raise RuntimeError("Failed to read a frame from the camera.")
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                norm = cv2.equalizeHist(gray)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    sample_no += 1
                    # Trim 10% off each side to reduce background in the crop.
                    w_rm = int(0.2 * w / 2)
                    sample_path = os.path.join(
                        DATASET_DIR, "User.%d.%d.jpg" % (student_id, sample_no)
                    )
                    cv2.imwrite(sample_path, norm[y:y + h, x + w_rm:x + w - w_rm])
                    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    cv2.waitKey(100)
                cv2.imshow("Capturing dataset (press '%s' to stop)" % QUIT_KEY, img)
                if cv2.waitKey(1) & 0xFF == ord(QUIT_KEY):
                    break
        finally:
            cam.release()
            cv2.destroyAllWindows()
        logger.info("Captured %d samples", sample_no)
        QMessageBox.information(
            self.main_window,
            "Dataset",
            "Captured %d face samples for %s." % (sample_no, name),
        )

    def train(self):
        """Train the LBPH recognizer on the captured dataset."""
        logger.info("Training the recognizer on %s", DATASET_DIR)

        def get_images_with_ids(path):
            faces = []
            ids = []
            if not os.path.isdir(path):
                raise RuntimeError(
                    "Dataset directory %r does not exist. "
                    "Run 'Dataset Creater' first." % path
                )
            for filename in sorted(os.listdir(path)):
                # Samples are named User.<id>.<sample>.jpg
                parts = filename.split(".")
                if len(parts) != 4 or parts[0] != "User" or not parts[1].isdigit():
                    logger.warning("Skipping unexpected file %r", filename)
                    continue
                image_path = os.path.join(path, filename)
                face_img = Image.open(image_path).convert("L")
                faces.append(np.array(face_img, "uint8"))
                ids.append(int(parts[1]))
            if not faces:
                raise RuntimeError(
                    "No training images found in %r. "
                    "Run 'Dataset Creater' first." % path
                )
            return np.array(ids), faces

        ids, faces = get_images_with_ids(DATASET_DIR)
        recognizer = create_recognizer()
        recognizer.train(faces, ids)
        os.makedirs(RECOGNIZER_DIR, exist_ok=True)
        recognizer.save(TRAINING_DATA_PATH)
        logger.info(
            "Training finished: %d images, model saved to %s",
            len(faces),
            TRAINING_DATA_PATH,
        )
        QMessageBox.information(
            self.main_window,
            "Training",
            "Trained on %d images. Model saved to %s."
            % (len(faces), TRAINING_DATA_PATH),
        )

    def recognize(self):
        """Recognize faces, mark matched students present and write the
        attendance report."""
        logger.info("Starting recognition")
        if not os.path.isfile(TRAINING_DATA_PATH):
            raise RuntimeError(
                "Trained model %r not found. Run 'Training data' first."
                % TRAINING_DATA_PATH
            )

        face_cascade = load_face_cascade()
        recognizer = create_recognizer()
        recognizer.read(TRAINING_DATA_PATH)
        cam = open_camera()
        font = cv2.FONT_HERSHEY_SIMPLEX
        try:
            while True:
                ret, img = cam.read()
                if not ret:
                    raise RuntimeError("Failed to read a frame from the camera.")
                gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                for (x, y, w, h) in faces:
                    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)
                    label, confidence = recognizer.predict(gray[y:y + h, x:x + w])
                    profile = get_profile(label)
                    # Lower LBPH distance means a better match; only accept
                    # (and mark present) below the threshold.
                    if confidence < RECOGNITION_THRESHOLD and profile is not None:
                        mark_present(label)
                        cv2.putText(img, str(profile[0]), (x, y + h + 30),
                                    font, 1, (0, 255, 0), 2, cv2.LINE_AA)
                        cv2.putText(img, str(profile[1]), (x, y + h + 60),
                                    font, 1, (0, 255, 0), 2, cv2.LINE_AA)
                        cv2.putText(img, str(profile[2]), (x, y + h + 90),
                                    font, 1, (0, 255, 0), 2, cv2.LINE_AA)
                    else:
                        cv2.putText(img, "unknown", (x, y + h + 30),
                                    font, 1, (0, 0, 255), 2, cv2.LINE_AA)
                cv2.imshow("Recognition (press '%s' to quit)" % QUIT_KEY, img)
                if cv2.waitKey(1) & 0xFF == ord(QUIT_KEY):
                    break
        finally:
            cam.release()
            cv2.destroyAllWindows()

        present = get_present_students()
        os.makedirs(ATTENDANCE_DIR, exist_ok=True)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(ATTENDANCE_FILE, "a") as report:
            report.write("--- Attendance %s ---\n" % timestamp)
            if present:
                for student_id, name, rollno in present:
                    report.write(
                        "ID: %s, Name: %s, Rollno: %s\n"
                        % (student_id, name, rollno)
                    )
            else:
                report.write("No students recognized.\n")
        reset_attendance()
        logger.info(
            "Recognition ended; %d student(s) marked present", len(present)
        )
        QMessageBox.information(
            self.main_window,
            "Recognition",
            "%d student(s) marked present. Report appended to %s."
            % (len(present), ATTENDANCE_FILE),
        )

    def send_mail(self):
        """Email the attendance report using SMTP credentials taken from
        environment variables (never hardcoded)."""
        username = os.environ.get("SMTP_USERNAME")
        password = os.environ.get("SMTP_PASSWORD")
        from_addr = os.environ.get("MAIL_FROM", username)
        to_addr = os.environ.get("MAIL_TO")
        host = os.environ.get("SMTP_HOST", "smtp.gmail.com")
        port = int(os.environ.get("SMTP_PORT", "587"))

        missing = [
            var
            for var, value in (
                ("SMTP_USERNAME", username),
                ("SMTP_PASSWORD", password),
                ("MAIL_TO", to_addr),
            )
            if not value
        ]
        if missing:
            raise RuntimeError(
                "Missing environment variables: %s. "
                "See README.md for mail configuration." % ", ".join(missing)
            )
        if not os.path.isfile(ATTENDANCE_FILE):
            raise RuntimeError(
                "Attendance report %r not found. Run 'Recognize' first."
                % ATTENDANCE_FILE
            )

        with open(ATTENDANCE_FILE) as report:
            attachment = MIMEText(report.read())
        attachment.add_header(
            "Content-Disposition", "attachment", filename="attendance.txt"
        )
        msg = MIMEMultipart()
        msg["From"] = from_addr
        msg["To"] = to_addr
        msg["Subject"] = "Attendance report %s" % datetime.now().strftime(
            "%Y-%m-%d"
        )
        msg.attach(attachment)

        logger.info("Sending attendance report to %s via %s:%d", to_addr, host, port)
        with smtplib.SMTP(host, port, timeout=30) as server:
            server.ehlo()
            server.starttls()
            server.ehlo()
            server.login(username, password)
            server.sendmail(from_addr, [to_addr], msg.as_string())
        logger.info("Attendance report sent")
        QMessageBox.information(
            self.main_window, "Mail", "Attendance report sent to %s." % to_addr
        )

    def retranslateUi(self, MainWindow):
        _translate = QtCore.QCoreApplication.translate
        MainWindow.setWindowTitle(
            _translate("MainWindow", "Attendance Management Application")
        )
        self.label.setText(_translate("MainWindow", "Attendance Management Application"))
        self.label_2.setText(_translate("MainWindow", "1.Detect the face"))
        self.pushButton.setText(_translate("MainWindow", "Detect"))
        self.label_3.setText(_translate("MainWindow", "2.Take pic\'s for dataset"))
        self.pushButton_2.setText(_translate("MainWindow", "Dataset Creater"))
        self.label_4.setText(_translate("MainWindow", "3.Training the Dataset"))
        self.pushButton_3.setText(_translate("MainWindow", "Training data"))
        self.label_5.setText(_translate("MainWindow", "4.Recognize the  face"))
        self.pushButton_4.setText(_translate("MainWindow", "Recognize"))
        self.label_6.setText(_translate("MainWindow", "5.Mail the Text"))
        self.pushButton_5.setText(_translate("MainWindow", "Mail"))
        self.menuFile.setTitle(_translate("MainWindow", "File"))
        self.actionExit.setText(_translate("MainWindow", "exit"))


def main():
    logger.info("Application is starting")
    init_db()
    app = QtWidgets.QApplication(sys.argv)
    main_window = QtWidgets.QMainWindow()
    ui = Ui_MainWindow()
    ui.setupUi(main_window)
    main_window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
