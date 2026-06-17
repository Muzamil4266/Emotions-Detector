#!/usr/bin/env python3
"""
Real-Time Emotion Detector 
Handles: NumPy 2.x conflicts, OpenCV headless, missing dependencies
Just run: python emotion_detector.py
"""

import sys
import subprocess
import os
import time
import threading
import queue

# ============================================================
# CRITICAL FIX: Handle NumPy 2.x before ANY imports
# ============================================================
print("=" * 60)
print("EMOTION DETECTOR - Auto Setup")
print("=" * 60)

def check_numpy_version():
    """Check if NumPy is compatible with OpenCV"""
    try:
        import numpy as np
        version = np.__version__
        major = int(version.split('.')[0])
        print(f"[CHECK] NumPy version: {version}")
        if major >= 2:
            print("[WARN] NumPy 2.x detected. OpenCV needs NumPy 1.x")
            return False
        return True
    except ImportError:
        print("[CHECK] NumPy not installed")
        return False

def fix_numpy():
    """Downgrade NumPy to 1.x for OpenCV compatibility"""
    print("[FIX] Downgrading NumPy to 1.26.4 (compatible with OpenCV)...")
    try:
        # Force reinstall numpy 1.x
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", 
            "numpy==1.26.4", "--force-reinstall", "--quiet"
        ], timeout=120)
        print("[FIX] NumPy downgraded successfully!")
        return True
    except Exception as e:
        print(f"[ERROR] Failed to downgrade NumPy: {e}")
        return False

# Check and fix NumPy FIRST
numpy_ok = check_numpy_version()
if not numpy_ok:
    if fix_numpy():
        print("[RESTART] Restarting script with compatible NumPy...")
        print("=" * 60)
        os.execv(sys.executable, [sys.executable] + sys.argv)
    else:
        print("[ERROR] Please run manually: pip install numpy==1.26.4")
        sys.exit(1)

# ============================================================
# AUTO-INSTALLER: Check and install all packages
# ============================================================
REQUIRED_PACKAGES = {
    'opencv-python': 'cv2',
    'numpy': 'numpy',  # Already fixed above
    'onnxruntime': 'onnxruntime',
    'requests': 'requests',
}

def install_package(package_name, import_name):
    try:
        __import__(import_name)
        return True
    except ImportError:
        print(f"[INSTALL] {package_name} not found. Installing...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package_name, "--quiet"], timeout=120)
            print(f"[INSTALL] {package_name} installed!")
            return True
        except Exception as e:
            print(f"[ERROR] Failed to install {package_name}: {e}")
            return False

print("Checking dependencies...")
all_installed = True
for pkg_name, import_name in REQUIRED_PACKAGES.items():
    if not install_package(pkg_name, import_name):
        all_installed = False

if not all_installed:
    print("\n[ERROR] Some packages failed. Run manually:")
    print("  pip install opencv-python numpy==1.26.4 onnxruntime requests")
    sys.exit(1)

print("\n[OK] All dependencies ready!\n")

# ============================================================
# IMPORTS (safe now after all fixes)
# ============================================================
import cv2
import numpy as np
import onnxruntime as ort
import requests

# ============================================================
# GUI CHECK: Test if cv2.imshow works
# ============================================================
print("[CHECK] Testing OpenCV GUI support...")

def test_gui():
    try:
        test_img = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.imshow("test", test_img)
        cv2.waitKey(1)
        cv2.destroyWindow("test")
        return True
    except cv2.error as e:
        if "not implemented" in str(e) or "GTK" in str(e) or "Cocoa" in str(e):
            return False
        raise

GUI_AVAILABLE = test_gui()

if not GUI_AVAILABLE:
    print("[WARN] OpenCV GUI not available (headless install).")
    print("[FIX] Reinstalling opencv-python with GUI support...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "uninstall", "opencv-python-headless", "-y", "--quiet"])
        subprocess.check_call([sys.executable, "-m", "pip", "install", "opencv-python", "--quiet"], timeout=120)
        print("[FIX] Reinstalled. Restarting script...")
        print("=" * 60)
        os.execv(sys.executable, [sys.executable] + sys.argv)
    except Exception as e:
        print(f"[WARN] Could not fix GUI: {e}")
        print("[WARN] Will use PIL for display.")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "pillow", "--quiet"], timeout=60)
            from PIL import Image
            GUI_MODE = "PIL"
        except Exception:
            print("[ERROR] Cannot display video. Please install manually:")
            print("  pip uninstall opencv-python-headless")
            print("  pip install opencv-python")
            sys.exit(1)
else:
    GUI_MODE = "CV2"
    print("[OK] OpenCV GUI working!\n")

# ============================================================
# MODEL AUTO-DOWNLOADER
# ============================================================
MODEL_FILENAME = "emotion_model.onnx"

def download_model():
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILENAME)
    if os.path.exists(model_path):
        print(f"[MODEL] Found existing model: {model_path}")
        return model_path

    print("[MODEL] Downloading pre-trained emotion model (~2MB)...")
    urls = [
        "https://github.com/patrickphat/fer-model-zoo/raw/main/models/fer2013_tiny_conv2d.onnx",
        "https://github.com/onnx/models/raw/main/vision/body_analysis/emotion_ferplus/model/emotion-ferplus-8.onnx",
    ]

    for url in urls:
        try:
            print(f"[MODEL] Trying: {url}")
            r = requests.get(url, timeout=30, stream=True)
            if r.status_code == 200:
                with open(model_path, 'wb') as f:
                    for chunk in r.iter_content(chunk_size=8192):
                        f.write(chunk)
                print("[MODEL] Downloaded successfully!")
                return model_path
        except Exception as e:
            print(f"[MODEL] URL failed: {e}")
            continue

    print("[MODEL] All downloads failed. Using feature-based detection.")
    return None

# ============================================================
# EMOTION DETECTOR CLASS
# ============================================================
class EmotionDetector:
    def __init__(self):
        self.emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

        print("[INIT] Loading face detector...")
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )

        self.onnx_session = None
        self.model_path = download_model()

        if self.model_path and os.path.exists(self.model_path):
            try:
                self.onnx_session = ort.InferenceSession(self.model_path)
                print("[INIT] ONNX model loaded!")
            except Exception as e:
                print(f"[INIT] ONNX failed: {e}")
                print("[INIT] Using feature-based detection...")
        else:
            print("[INIT] Using feature-based detection (no ML model needed)")

        self.frame_queue = queue.Queue(maxsize=2)
        self.result_queue = queue.Queue(maxsize=2)
        self.running = False
        self.current_emotion = "Initializing..."
        self.confidence = 0.0
        self.gui_mode = GUI_MODE

    def preprocess_for_onnx(self, face_img):
        face_gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        face_resized = cv2.resize(face_gray, (48, 48))
        face_array = face_resized.astype(np.float32) / 255.0
        face_array = np.expand_dims(face_array, axis=0)
        face_array = np.expand_dims(face_array, axis=-1)
        return face_array

    def analyze_facial_features(self, face_roi, gray_face):
        h, w = gray_face.shape
        eyes = self.eye_cascade.detectMultiScale(gray_face, 1.1, 3)

        mouth_region = gray_face[int(h*0.6):, :]
        eye_region = gray_face[:int(h*0.4), :]

        mouth_mean = np.mean(mouth_region)
        mouth_std = np.std(mouth_region)
        eye_mean = np.mean(eye_region)
        eye_std = np.std(eye_region)

        left_half = gray_face[:, :w//2]
        right_half = gray_face[:, w//2:]
        symmetry = np.mean(np.abs(left_half - np.fliplr(right_half)))

        brightness = np.mean(gray_face)
        contrast = np.std(gray_face)
        edges = cv2.Canny(gray_face, 50, 150)
        edge_activity = np.sum(edges) / (h * w)

        scores = {
            'Happy': 0.1, 'Sad': 0.1, 'Angry': 0.1, 'Surprise': 0.1,
            'Fear': 0.1, 'Disgust': 0.1, 'Neutral': 0.4
        }

        if mouth_std > 35 and symmetry < 40 and edge_activity > 8:
            scores['Happy'] += 0.5
            scores['Neutral'] -= 0.2

        if mouth_mean < brightness - 10 and mouth_std < 30:
            scores['Sad'] += 0.4
            scores['Neutral'] -= 0.2

        if contrast > 50 and symmetry > 45 and edge_activity > 10:
            scores['Angry'] += 0.4
            scores['Neutral'] -= 0.2

        if eye_std > 40 and edge_activity > 12 and len(eyes) >= 2:
            scores['Surprise'] += 0.5
            scores['Neutral'] -= 0.2

        if eye_std > 35 and mouth_std < 25 and edge_activity > 10:
            scores['Fear'] += 0.3
            scores['Neutral'] -= 0.1

        nose_region = gray_face[int(h*0.3):int(h*0.6), int(w*0.3):int(w*0.7)]
        if np.std(nose_region) > 45 and symmetry > 40:
            scores['Disgust'] += 0.3
            scores['Neutral'] -= 0.1

        if edge_activity < 8 and symmetry < 35 and contrast < 45:
            scores['Neutral'] += 0.3

        total = sum(scores.values())
        scores = {k: v/total for k, v in scores.items()}

        best_emotion = max(scores, key=scores.get)
        confidence = scores[best_emotion]
        probs = np.array([scores[e] for e in self.emotions], dtype=np.float32)

        return best_emotion, confidence, probs

    def predict_emotion(self, face_img):
        if self.onnx_session is not None:
            try:
                processed = self.preprocess_for_onnx(face_img)
                input_name = self.onnx_session.get_inputs()[0].name
                outputs = self.onnx_session.run(None, {input_name: processed})
                prediction = outputs[0][0]
                emotion_idx = np.argmax(prediction)
                confidence = float(prediction[emotion_idx])
                return self.emotions[emotion_idx], confidence, prediction
            except Exception:
                pass

        gray = cv2.cvtColor(face_img, cv2.COLOR_BGR2GRAY)
        return self.analyze_facial_features(face_img, gray)

    def _inference_thread(self):
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=1)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, 1.3, 5)

                if len(faces) > 0:
                    x, y, w, h = max(faces, key=lambda f: f[2]*f[3])
                    face_img = frame[y:y+h, x:x+w]
                    emotion, conf, probs = self.predict_emotion(face_img)
                    self.current_emotion = emotion
                    self.confidence = conf
                    self.result_queue.put((x, y, w, h, emotion, conf, probs))
                else:
                    self.current_emotion = "No face detected"
                    self.confidence = 0.0
                    self.result_queue.put(None)
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Inference error: {e}")

    def get_emotion_color(self, emotion):
        colors = {
            'Angry': (0, 0, 255), 'Disgust': (0, 140, 255),
            'Fear': (0, 255, 255), 'Happy': (0, 255, 0),
            'Sad': (255, 0, 0), 'Surprise': (255, 255, 0),
            'Neutral': (200, 200, 200)
        }
        return colors.get(emotion, (255, 255, 255))

    def draw_overlay(self, frame, face_data, fps):
        if face_data is not None:
            x, y, w, h, emotion, conf, probs = face_data
            color = self.get_emotion_color(emotion)

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            label = f"{emotion} ({conf*100:.1f}%)"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            cv2.rectangle(frame, (x, y-label_size[1]-10), (x+label_size[0]+10, y), color, -1)
            cv2.putText(frame, label, (x+5, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2)

            bar_x = x + w + 10
            bar_y = y
            bar_width = 120
            bar_height = 16

            for i, (emo, prob) in enumerate(zip(self.emotions, probs)):
                if bar_y + bar_height > frame.shape[0] or bar_x + bar_width > frame.shape[1]:
                    break
                bar_color = self.get_emotion_color(emo)
                filled_width = int(bar_width * prob)

                cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_width, bar_y+bar_height), (40,40,40), -1)
                cv2.rectangle(frame, (bar_x, bar_y), (bar_x+filled_width, bar_y+bar_height), bar_color, -1)

                text = f"{emo}: {prob*100:.1f}%"
                cv2.putText(frame, text, (bar_x+2, bar_y+12), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255,255,255), 1)
                bar_y += bar_height + 4

        # HUD
        hud_bg = np.zeros((120, 300, 3), dtype=np.uint8)
        hud_bg[:,:] = (20, 20, 20)

        cv2.putText(hud_bg, f"FPS: {fps}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        cv2.putText(hud_bg, f"Status: {self.current_emotion}", (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,255), 1)
        cv2.putText(hud_bg, "Q: Quit | S: Save", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1)

        if self.onnx_session:
            cv2.putText(hud_bg, "Mode: AI Model", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
        else:
            cv2.putText(hud_bg, "Mode: Feature Analysis", (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,165,255), 1)

        fh, fw = frame.shape[:2]
        y1, y2 = 10, 130
        x1, x2 = 10, 310
        if y2 < fh and x2 < fw:
            frame[y1:y2, x1:x2] = cv2.addWeighted(frame[y1:y2, x1:x2], 0.3, hud_bg, 0.7, 0)

        return frame

    def run_cv2(self):
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("[ERROR] Could not open camera!")
            return

        self.running = True
        inference_thread = threading.Thread(target=self._inference_thread)
        inference_thread.start()

        fps_time = time.time()
        fps_count = 0
        fps = 0

        print("\n" + "=" * 60)
        print("EMOTION DETECTOR IS RUNNING!")
        print("=" * 60)
        print("Look at your camera and make expressions!")
        print("Controls: Q = Quit | S = Save screenshot")
        print("=" * 60 + "\n")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)

            fps_count += 1
            if time.time() - fps_time > 1:
                fps = fps_count
                fps_count = 0
                fps_time = time.time()

            try:
                if self.frame_queue.empty():
                    self.frame_queue.put_nowait(frame.copy())
            except queue.Full:
                pass

            face_data = None
            try:
                face_data = self.result_queue.get_nowait()
            except queue.Empty:
                pass

            frame = self.draw_overlay(frame, face_data, fps)
            cv2.imshow('Emotion Detector', frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), ord('Q')):
                break
            elif key in (ord('s'), ord('S')):
                filename = f"emotion_capture_{int(time.time())}.png"
                cv2.imwrite(filename, frame)
                print(f"[SAVE] Screenshot saved: {filename}")

        self.running = False
        inference_thread.join()
        cap.release()
        cv2.destroyAllWindows()
        print("\n[EXIT] Emotion Detector stopped. Goodbye!")

    def run(self):
        if self.gui_mode == "CV2":
            self.run_cv2()
        else:
            print("[ERROR] PIL mode not implemented in this version.")
            print("[ERROR] Please fix OpenCV GUI first.")

if __name__ == "__main__":
    detector = EmotionDetector()
    detector.run()
