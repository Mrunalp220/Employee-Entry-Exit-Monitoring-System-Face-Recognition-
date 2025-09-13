"""
Employee Entry-Exit Monitoring System (Face Recognition)
Single-file starter implementation.

Requirements:
- Python 3.8+
- pip install face_recognition opencv-python firebase-admin numpy

Folder structure expected (relative to this script):
./known_faces/
    /Alice/
        1.jpg
        2.jpg
    /Bob/
        1.jpg
        2.jpg

Firebase setup:
1. Create a Firebase project and Realtime Database (or Firestore - adjust code).
2. Create a service account JSON key and save it as 'serviceAccountKey.json' beside this script.
3. Enable realtime DB and set rules appropriately for testing.

What this script does:
- Loads known face images and computes face encodings.
- Starts webcam, detects faces in realtime, matches against known encodings.
- Maintains an in-memory presence table (who is currently 'present').
  - When a person is first seen -> logs an ENTRY event to Firebase.
  - When a person is absent for more than EXIT_GRACE seconds -> logs an EXIT event to Firebase.
- Logs stored in Firebase Realtime Database under /attendance_logs/<timestamp>

Notes & next steps (optional):
- To build a dashboard, use the Firebase data as the source, and show latest logs + present set.
- For production/higher accuracy: add more training images per person, handle occlusion, lighting, and use a proper tracker (e.g., SORT/DeepSORT) for ID consistency.

"""

import os
import time
import datetime
import cv2
import face_recognition
import numpy as np
import firebase_admin
from firebase_admin import credentials, db

# ------------------------- USER CONFIG -------------------------
KNOWN_FACES_DIR = "known_faces"
VIDEO_SOURCE = 0  # 0 = default webcam
FRAME_RESIZE_SCALE = 0.5  # speed up processing
TOLERANCE = 0.48  # face distance threshold (lower = stricter)
MODEL = "hog"  # 'hog' (faster CPU) or 'cnn' (GPU/accuracy, slower)
EXIT_GRACE = 8.0  # seconds of absence before marking as exited
FIREBASE_DB_URL = "https://your-project-id-default-rtdb.firebaseio.com/"  # set your DB URL
SERVICE_ACCOUNT_JSON = "serviceAccountKey.json"
# ----------------------------------------------------------------


def init_firebase():
    """Initializes Firebase app using service account JSON."""
    if not os.path.exists(SERVICE_ACCOUNT_JSON):
        print("[WARN] Firebase service account JSON not found. Firebase logging DISABLED.")
        return None
    cred = credentials.Certificate(SERVICE_ACCOUNT_JSON)
    try:
        firebase_admin.initialize_app(cred, {
            'databaseURL': FIREBASE_DB_URL
        })
        print("[INFO] Firebase initialized.")
        return db.reference('/')
    except Exception as e:
        print("[ERROR] Firebase init failed:", e)
        return None


def timestamp_now_iso():
    return datetime.datetime.utcnow().replace(microsecond=0).isoformat() + 'Z'


def firebase_log(root_ref, name, action):
    """Logs an entry/exit event to Firebase Realtime Database.
       root_ref: firebase db reference or None
       name: str
       action: 'entry' | 'exit'
    """
    log = {
        'name': name,
        'action': action,
        'timestamp_utc': timestamp_now_iso()
    }
    if root_ref is None:
        print("[LOG_LOCAL]", log)
        return
    try:
        key = root_ref.child('attendance_logs').push(log)
        print(f"[FIREBASE] Logged {action} for {name} -> {key.key}")
    except Exception as e:
        print("[ERROR] Failed to write to Firebase:", e)


def load_known_faces(known_dir):
    """Loads images from known_dir and returns two lists: encodings and names.
       Expects subfolders for each person's name with one or more jpg/png files.
    """
    known_encodings = []
    known_names = []

    if not os.path.exists(known_dir):
        raise FileNotFoundError(f"Known faces directory not found: {known_dir}")

    for person_name in os.listdir(known_dir):
        person_dir = os.path.join(known_dir, person_name)
        if not os.path.isdir(person_dir):
            continue
        for filename in os.listdir(person_dir):
            filepath = os.path.join(person_dir, filename)
            # allow common image types
            if not filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue
            image = face_recognition.load_image_file(filepath)
            encs = face_recognition.face_encodings(image)
            if len(encs) == 0:
                print(f"[WARN] No faces found in {filepath}, skipping.")
                continue
            # if multiple faces in a sample image, take the first
            known_encodings.append(encs[0])
            known_names.append(person_name)
            print(f"[INFO] Loaded encoding for {person_name} from {filename}")

    print(f"[INFO] Total known faces loaded: {len(known_names)}")
    return known_encodings, known_names


def main():
    # init firebase
    firebase_root = init_firebase()

    # load known faces
    try:
        known_encodings, known_names = load_known_faces(KNOWN_FACES_DIR)
    except Exception as e:
        print("[FATAL] Failed to load known faces:", e)
        return

    if len(known_encodings) == 0:
        print("[FATAL] No known face encodings. Add images and restart.")
        return

    video = cv2.VideoCapture(VIDEO_SOURCE)
    if not video.isOpened():
        print("[FATAL] Cannot access video source.")
        return

    # presence state: dict name -> {last_seen: timestamp, present: bool}
    presence = {}

    print("[INFO] Starting video capture. Press 'q' to quit.")

    try:
        while True:
            ret, frame = video.read()
            if not ret:
                print("[WARN] Failed to read frame from camera. Exiting.")
                break

            # resize frame for faster processing
            small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_SCALE, fy=FRAME_RESIZE_SCALE)
            rgb_small_frame = small_frame[:, :, ::-1]  # BGR -> RGB

            # detect faces and get encodings
            face_locations = face_recognition.face_locations(rgb_small_frame, model=MODEL)
            face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

            seen_this_frame = set()
            for face_encoding, face_location in zip(face_encodings, face_locations):
                # Compare with known encodings
                distances = face_recognition.face_distance(known_encodings, face_encoding)
                if len(distances) == 0:
                    continue
                best_idx = np.argmin(distances)
                best_dist = float(distances[best_idx])

                if best_dist <= TOLERANCE:
                    name = known_names[best_idx]
                else:
                    name = "Unknown"

                # scale face_location back to original frame size
                top, right, bottom, left = face_location
                scale = 1.0 / FRAME_RESIZE_SCALE
                top = int(top * scale)
                right = int(right * scale)
                bottom = int(bottom * scale)
                left = int(left * scale)

                # Draw box + label
                cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
                cv2.putText(frame, f"{name}", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

                if name != "Unknown":
                    seen_this_frame.add(name)
                    now_ts = time.time()
                    if name not in presence or not presence[name]['present']:
                        # New entry detected
                        presence[name] = {'last_seen': now_ts, 'present': True}
                        print(f"[EVENT] ENTRY detected for {name} at {timestamp_now_iso()}")
                        firebase_log(firebase_root, name, 'entry')
                    else:
                        # update last_seen
                        presence[name]['last_seen'] = now_ts

            # check for exits: if a person was present but not seen for EXIT_GRACE seconds
            now = time.time()
            for pname in list(presence.keys()):
                state = presence[pname]
                if state['present'] and (pname not in seen_this_frame):
                    # if we've not updated last_seen recently, check timeout
                    if now - state['last_seen'] > EXIT_GRACE:
                        presence[pname]['present'] = False
                        print(f"[EVENT] EXIT detected for {pname} at {timestamp_now_iso()}")
                        firebase_log(firebase_root, pname, 'exit')

            # Display small status bar with current present users
            present_now = [n for n, s in presence.items() if s['present']]
            status_bar = "Present: " + ", ".join(present_now)
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 30), (0, 0, 0), -1)
            cv2.putText(frame, status_bar, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

            cv2.imshow('Entry-Exit Monitor', frame)

            # keyboard handling
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        video.release()
        cv2.destroyAllWindows()
        print("[INFO] Clean shutdown")


if __name__ == '__main__':
    main()
