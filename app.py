import os
import sys

# --- PENYESUAIAN PATHING & CUDA ENVIRONMENT UNTUK PYINSTALLER (.exe) ---
if getattr(sys, 'frozen', False):
    # Jika berjalan sebagai .exe, gunakan direktori bundle sementara (_MEIPASS)
    base_dir = sys._MEIPASS
    
    # [FIX FPS DROP] Paksa PyTorch & CUDA mengenali lingkungan Windows
    os.environ['CUDA_MODULE_LOADING'] = 'LAZY'
    
    # Cari path bawaan sistem tempat NVIDIA menyimpan library CUDA (opsional tapi disarankan)
    system_path = os.environ.get('PATH', '')
    cuda_paths = [p for p in system_path.split(';') if 'NVIDIA GPU Computing Toolkit' in p or 'CUDA' in p]
    if cuda_paths:
        os.environ['PATH'] = ';'.join(cuda_paths) + ';' + system_path
else:
    # Jika berjalan sebagai skrip Python biasa
    base_dir = os.path.dirname(os.path.abspath(__file__))

# --- IMPORT MODULE BERAT SETELAH ENVIRONMENT DIATUR ---
import cv2
import time
import pygame
import numpy as np
import math
import random
import threading
from flask import Flask, render_template, Response, request, jsonify

# Matikan log warning dari Ultralytics (opsional agar terminal bersih)
os.environ['YOLO_VERBOSE'] = 'False' 
from ultralytics import YOLO
import torch # Wajib di-import untuk memaksa inisialisasi CUDA awal

app = Flask(__name__, template_folder=os.path.join(base_dir, 'templates'))

# [FIX FPS DROP] Verifikasi Keras ke Terminal
print("="*40)
print(f"PyTorch Version : {torch.__version__}")
print(f"CUDA Available  : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU Name        : {torch.cuda.get_device_name(0)}")
else:
    print("WARNING: CUDA TIDAK TERDETEKSI! Aplikasi berjalan di CPU.")
print("="*40)

# --- 1. INISIALISASI SISTEM ---
pygame.mixer.init()

SFX_DIR = os.path.join(base_dir, 'sfx')
available_sfx = [os.path.join(SFX_DIR, f) for f in os.listdir(SFX_DIR) if f.lower().endswith(('.wav', '.mp3', '.ogg'))] if os.path.exists(SFX_DIR) else []
if not os.path.exists(SFX_DIR): os.makedirs(SFX_DIR)

print("Memuat model YOLOv8 Nano...")
model_path = os.path.join(base_dir, 'yolov8n.pt')
model = YOLO(model_path)

# --- 2. GLOBAL STATE VARIABLES ---
roi_points = []
zone_polygon = None
is_monitoring = False
monitoring_start_timestamp = 0

settings = {'alarm_delay': 5.0, 'start_delay': 3.0}

distraction_start_time = None
is_alarm_playing = False
alarm_sound = None

last_box_geometry = None
last_activity_time = 0
KINEMATIC_COOLDOWN = 2.5 
ACTIVITY_THRESHOLD = 3.0

# Variabel Komunikasi Antar-Thread
raw_frame = None
raw_frame_lock = threading.Lock()
latest_encoded_frame = None
encoded_frame_lock = threading.Lock()

# VARIABEL ANALYTICS & TELEMETRY
alarm_trigger_count = 0
current_status_text = "Menunggu Setup"
live_logs = ["[SYS] Flask Server Started.", "[SYS] Menunggu pembuatan zona..."]
last_logged_status = ""

def add_log(message):
    global live_logs
    time_str = time.strftime("%H:%M:%S")
    formatted_msg = f"[{time_str}] {message}"
    if not live_logs or live_logs[-1] != formatted_msg:
        live_logs.append(formatted_msg)
        if len(live_logs) > 8: 
            live_logs.pop(0)

# --- 3. THREAD 1: ASYNCHRONOUS FRAME GRABBER (I/O DECOUPLING) ---
def camera_io_worker():
    """Mengambil frame dari webcam secepat mungkin tanpa diblokir oleh YOLO"""
    global raw_frame
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    while True:
        success, frame = cap.read()
        if success:
            with raw_frame_lock:
                raw_frame = frame.copy()
        else:
            time.sleep(0.01)

# --- 4. THREAD 2: YOLO INFERENCE & LOGIC ---
def yolo_logic_worker():
    """Memproses frame terbaru yang tersedia di memori"""
    global raw_frame, latest_encoded_frame, is_monitoring, monitoring_start_timestamp
    global distraction_start_time, is_alarm_playing, alarm_sound
    global last_box_geometry, last_activity_time
    global alarm_trigger_count, current_status_text, last_logged_status

    prev_time = 0

    # Tunggu sampai Thread 1 berhasil mendapatkan frame pertama dari webcam
    while raw_frame is None:
        time.sleep(0.1)

    while True:
        # Ambil frame mentah dengan cepat dari Thread 1
        with raw_frame_lock:
            frame = raw_frame.copy()

        current_time = time.time()
        fps = 1 / (current_time - prev_time) if (current_time - prev_time) > 0 else 0
        prev_time = current_time

        if not is_monitoring:
            cv2.putText(frame, "STANDBY: Gambar/Edit Zona di Web", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if len(roi_points) >= 3:
                current_status_text = "Standby (Zona Tersimpan)"
            else:
                current_status_text = "Menunggu Setup"
        else:
            elapsed_since_start = current_time - monitoring_start_timestamp
            is_preparing = elapsed_since_start < settings['start_delay']

            results = model(frame, stream=True, classes=[67], device=0, half=True, verbose=False)
            saved_boxes = sorted([(int(b.xyxy[0][0]), int(b.xyxy[0][1]), int(b.xyxy[0][2]), int(b.xyxy[0][3]), b.conf[0]) for r in results for b in r.boxes], key=lambda x: x[4], reverse=True)

            overlay = frame.copy()
            cv2.fillPoly(overlay, [zone_polygon], (0, 100, 0))
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)
            cv2.polylines(frame, [zone_polygon], isClosed=True, color=(0, 255, 0), thickness=2)

            is_phone_safe = False
            phone_status = ""
            status_color = (255, 255, 255)

            if is_preparing:
                is_phone_safe = True
                countdown = int(settings['start_delay'] - elapsed_since_start) + 1
                phone_status = f"PERSIAPAN... Mulai dalam {countdown}s"
                status_color = (0, 255, 255)
                if len(saved_boxes) > 0:
                    x1, y1, x2, y2, conf = saved_boxes[0]
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
            else:
                if len(saved_boxes) > 0:
                    x1, y1, x2, y2, conf = saved_boxes[0]
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    w, h = x2 - x1, y2 - y1

                    if cv2.pointPolygonTest(zone_polygon, (cx, cy), measureDist=False) >= 0:
                        if last_box_geometry is not None:
                            last_cx, last_cy, last_w, last_h = last_box_geometry
                            if (math.hypot(cx - last_cx, cy - last_cy) + (abs(w - last_w) + abs(h - last_h)) * 0.5) > ACTIVITY_THRESHOLD:
                                last_activity_time = current_time 
                        
                        last_box_geometry = (cx, cy, w, h)
                        cooldown_remaining = KINEMATIC_COOLDOWN - (current_time - last_activity_time)
                        
                        if cooldown_remaining > 0:
                            is_phone_safe, phone_status, status_color = False, f"Main HP! ({cooldown_remaining:.1f}s)", (0, 165, 255)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)  
                        else:
                            is_phone_safe, phone_status, status_color = True, "Ponsel Diletakkan", (0, 255, 0)
                            cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)  
                    else:
                        last_box_geometry, last_activity_time = None, 0
                        is_phone_safe, phone_status, status_color = False, "Di Luar Zona!", (0, 0, 255)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), status_color, 2)  
                else:
                    last_box_geometry, last_activity_time = None, 0
                    is_phone_safe, phone_status, status_color = False, "Ponsel Tidak Terlihat!", (0, 0, 255)

            current_status_text = phone_status
            if phone_status != last_logged_status and "PERSIAPAN" not in phone_status:
                add_log(f"STATE: {phone_status}")
                last_logged_status = phone_status

            if not is_phone_safe and not is_preparing:
                if distraction_start_time is None: distraction_start_time = current_time
                elapsed = current_time - distraction_start_time
                cv2.putText(frame, f"Alarm: {elapsed:.1f}s / {settings['alarm_delay']}s", (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

                if elapsed >= settings['alarm_delay'] and not is_alarm_playing:
                    alarm_trigger_count += 1
                    add_log(f"[! ALARM !] Pelanggaran Tercatat (Ke-{alarm_trigger_count})")
                    if available_sfx:
                        try:
                            alarm_sound = pygame.mixer.Sound(random.choice(available_sfx))
                            alarm_sound.play(loops=-1)
                        except: pass
                    is_alarm_playing = True
            else:
                distraction_start_time = None
                if is_alarm_playing:
                    if alarm_sound: alarm_sound.stop()
                    is_alarm_playing = False
                    add_log("[INFO] HP Dikembalikan. Alarm Berhenti.")

            cv2.putText(frame, f"Status: {phone_status}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)

        cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # Kompresi MJPEG yang dioptimalkan
        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), 65]
        ret, buffer = cv2.imencode('.jpg', frame, encode_param)
        
        # Kirim hasil encode ke Thread Web
        with encoded_frame_lock:
            latest_encoded_frame = buffer.tobytes()

# Inisialisasi Multithreading Paralel
threading.Thread(target=camera_io_worker, daemon=True).start()
threading.Thread(target=yolo_logic_worker, daemon=True).start()

# --- 5. RUTEL API FLASK (WEB THREAD) ---
def generate_frames():
    while True:
        with encoded_frame_lock:
            frame = latest_encoded_frame
        if frame is not None:
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.01)

@app.route('/')
def index(): return render_template('index.html')

@app.route('/video_feed')
def video_feed(): return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/get_stats')
def get_stats():
    return jsonify({
        "alarm_count": alarm_trigger_count,
        "status": current_status_text,
        "logs": live_logs
    })

@app.route('/set_roi', methods=['POST'])
def set_roi():
    global roi_points, zone_polygon, is_monitoring, monitoring_start_timestamp, settings
    data = request.json
    settings['alarm_delay'] = float(data.get('alarm_delay', 5.0))
    settings['start_delay'] = float(data.get('start_delay', 3.0))

    if len(data.get('points', [])) >= 3:
        roi_points = [(int(p['x']), int(p['y'])) for p in data.get('points')]
        zone_polygon = np.array(roi_points, np.int32)
        is_monitoring = True
        monitoring_start_timestamp = time.time()
        add_log("[SYS] Safe Zone Terkunci. Memulai monitoring.")
        return jsonify({"status": "success"})
    return jsonify({"status": "error"}), 400

@app.route('/stop_system', methods=['POST'])
def stop_system():
    global is_monitoring, distraction_start_time, is_alarm_playing, alarm_sound
    global last_box_geometry, last_activity_time
    
    is_monitoring = False
    distraction_start_time = None
    last_box_geometry = None
    last_activity_time = 0
    
    if is_alarm_playing and alarm_sound:
        alarm_sound.stop()
        is_alarm_playing = False
        
    add_log("[SYS] Monitoring dihentikan (Standby).")
    return jsonify({"status": "success"})

@app.route('/reset_system', methods=['POST'])
def reset_system():
    global roi_points, zone_polygon, is_monitoring, distraction_start_time, is_alarm_playing, alarm_sound
    global alarm_trigger_count, live_logs, last_logged_status
    roi_points, zone_polygon, is_monitoring, distraction_start_time = [], None, False, None
    alarm_trigger_count = 0 
    live_logs = ["[SYS] Sistem direset secara menyeluruh."]
    last_logged_status = ""
    
    if is_alarm_playing and alarm_sound:
        alarm_sound.stop()
        is_alarm_playing = False
    return jsonify({"status": "success"})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)