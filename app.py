from flask import Flask, render_template, Response, jsonify, send_from_directory, request
import cv2
import threading
import time
import os
import json
import numpy as np

# Import các module tự xây dựng
from modules.face_analyzer import FaceAnalyzer
from modules.object_detector import ObjectDetector
from modules.fraud_engine import FraudEngine

app = Flask(__name__)

# Thư mục chứa ảnh bằng chứng
SNAPSHOT_DIR = os.path.abspath("snapshots")
os.makedirs(SNAPSHOT_DIR, exist_ok=True)

class CameraStream:
    def __init__(self):
        self.video = None
        self.is_running = True
        self.frame = None
        self.latest_data = {
            "fraud_score": 0,
            "status": "NORMAL",
            "active_violations": [],
            "alerts": [],
            "snapshots": [],
            "face_detected": False,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "head_pose_label": "Normal",
            "gaze_label": "Center",
            "gaze_vertical_label": "Center",
            "person_count": 0,
            "phone_detected": False,
            "phone_confidence": 0.0,
            "book_detected": False,
            "book_confidence": 0.0,
            "eye_distance": 0.0,
            "face_scale_label": "Normal",
            "partially_hidden": False,
            "fps": 0
        }
        
        # Khởi tạo các module xử lý
        self.face_analyzer = FaceAnalyzer()
        self.object_detector = ObjectDetector()
        self.fraud_engine = FraudEngine()
        
        # Biến cấu hình có thể điều chỉnh qua API
        self.yolo_enabled = True
        self.mediapipe_enabled = True
        
        # Mở camera trong Thread nền
        self.thread = threading.Thread(target=self._capture_loop, args=())
        self.thread.daemon = True
        self.thread.start()

    def _capture_loop(self):
        # Cố gắng kết nối camera
        self.video = cv2.VideoCapture(0)
        
        # Thiết lập kích thước webcam tối ưu hiệu năng
        self.video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        
        prev_time = 0
        frame_counter = 0
        fps = 0
        
        # Frame giả lập (Fallback frame) khi camera lỗi
        fallback_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        
        while self.is_running:
            start_proc_time = time.time()
            
            # Đọc camera thực tế
            success = False
            raw_frame = None
            if self.video is not None and self.video.isOpened():
                success, raw_frame = self.video.read()
                
            if not success or raw_frame is None:
                # Nếu camera lỗi, tự động tạo khung hình chẩn đoán chất lượng cao
                raw_frame = fallback_frame.copy()
                # Vẽ lưới radar/HUD giả lập
                cv2.rectangle(raw_frame, (20, 20), (620, 460), (0, 0, 255), 2)
                # Đường chéo
                cv2.line(raw_frame, (20, 20), (620, 460), (0, 0, 50), 1)
                cv2.line(raw_frame, (620, 20), (20, 460), (0, 0, 50), 1)
                # Chữ nhấp nháy
                blink = int(time.time() * 2) % 2
                text_color = (0, 0, 255) if blink == 1 else (0, 0, 100)
                cv2.putText(raw_frame, "WEBCAM INACTIVE / IN USE BY OTHER APP", (80, 240), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)
                cv2.putText(raw_frame, "[SIMULATION MODE ENABLED]", (190, 280), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                # Giả lập kết quả phân tích để giao diện không bị treo
                face_analysis = {
                    "face_detected": True, "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
                    "head_pose_label": "Normal", "gaze_label": "Center", "gaze_vertical_label": "Center",
                    "gaze_ratio_left": 0.5, "gaze_ratio_right": 0.5, "gaze_vertical_ratio_left": 0.5, "gaze_vertical_ratio_right": 0.5, "warning": "Simulated",
                    "eye_distance": 65.0, "face_scale_label": "Normal", "partially_hidden": False
                }
                object_analysis = {
                    "detections": [], "person_count": 1, "phone_detected": False, "phone_confidence": 0.0,
                    "book_detected": False, "book_confidence": 0.0
                }
                annotated_frame = raw_frame
            else:
                # Nếu camera chạy bình thường, chạy pipeline phân tích
                annotated_frame = raw_frame.copy()
                
                # Khởi tạo kết quả mặc định
                face_analysis = {
                    "face_detected": False, "yaw": 0.0, "pitch": 0.0, "roll": 0.0,
                    "head_pose_label": "Normal", "gaze_label": "Center", "gaze_vertical_label": "Center", "gaze_ratio_left": 0.5, "gaze_ratio_right": 0.5,
                    "gaze_vertical_ratio_left": 0.5, "gaze_vertical_ratio_right": 0.5,
                    "eye_distance": 0.0, "face_scale_label": "Normal", "partially_hidden": False
                }
                object_analysis = {
                    "detections": [], "person_count": 0, "phone_detected": False, "phone_confidence": 0.0,
                    "book_detected": False, "book_confidence": 0.0
                }
                
                # 1. Chạy MediaPipe Face Mesh
                if self.mediapipe_enabled:
                    try:
                        face_analysis, annotated_frame = self.face_analyzer.analyze(annotated_frame)
                    except Exception as e:
                        print(f"Lỗi MediaPipe: {e}")
                        
                # 2. Chạy YOLOv8 Object Detection
                if self.yolo_enabled:
                    try:
                        object_analysis, annotated_frame = self.object_detector.detect(annotated_frame)
                    except Exception as e:
                        print(f"Lỗi YOLOv8: {e}")
            
            # 3. Chạy Fraud Score Engine tổng hợp kết quả (truyền annotated_frame để lưu ảnh bằng chứng kèm AI HUD overlay)
            fraud_results = self.fraud_engine.update(face_analysis, object_analysis, annotated_frame)
            
            # 4. Tính toán FPS thực tế
            frame_counter += 1
            cur_time = time.time()
            if cur_time - prev_time >= 1.0:
                fps = frame_counter
                frame_counter = 0
                prev_time = cur_time
                
            # Vẽ FPS lên góc trên cùng bên phải HUD
            cv2.putText(annotated_frame, f"FPS: {fps}", (540, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            # 5. Cập nhật dữ liệu trạng thái mới nhất cho API / SSE
            self.latest_data = {
                "fraud_score": fraud_results["fraud_score"],
                "status": fraud_results["status"],
                "active_violations": fraud_results["active_violations"],
                "alerts": fraud_results["alerts"],
                "snapshots": self.fraud_engine.snapshots,
                "face_detected": face_analysis["face_detected"],
                "yaw": face_analysis["yaw"],
                "pitch": face_analysis["pitch"],
                "roll": face_analysis["roll"],
                "head_pose_label": face_analysis["head_pose_label"],
                "gaze_label": face_analysis["gaze_label"],
                "gaze_vertical_label": face_analysis.get("gaze_vertical_label", "Center"),
                "person_count": object_analysis["person_count"],
                "phone_detected": object_analysis["phone_detected"],
                "phone_confidence": object_analysis.get("phone_confidence", 0.0),
                "book_detected": object_analysis.get("book_detected", False),
                "book_confidence": object_analysis.get("book_confidence", 0.0),
                "eye_distance": face_analysis.get("eye_distance", 0.0),
                "face_scale_label": face_analysis.get("face_scale_label", "Normal"),
                "partially_hidden": face_analysis.get("partially_hidden", False),
                "fps": fps
            }
            
            # Lưu trữ frame đã vẽ đè HUD để stream
            self.frame = annotated_frame
            
            # Kiểm soát tốc độ loop khoảng 30 FPS để tránh quá tải CPU
            elapsed_proc = time.time() - start_proc_time
            sleep_time = max(0.01, 0.033 - elapsed_proc)
            time.sleep(sleep_time)

    def get_encoded_frame(self):
        """
        Lấy frame đã được nén dạng JPEG để gửi qua HTTP Stream.
        """
        if self.frame is None:
            return None
        success, jpeg = cv2.imencode('.jpg', self.frame)
        if success:
            return jpeg.tobytes()
        return None

    def reset_engine(self):
        self.fraud_engine.reset()

    def close(self):
        self.is_running = False
        if self.video is not None:
            self.video.release()
        self.face_analyzer.close()

# Khởi tạo Camera Stream toàn cục (Global)
camera_stream = None

def get_camera():
    global camera_stream
    if camera_stream is None:
        camera_stream = CameraStream()
    return camera_stream

@app.route('/')
def index():
    # Render giao diện chính của Dashboard
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    """
    Endpoint stream video MJPEG thời gian thực.
    """
    def gen():
        cam = get_camera()
        while cam.is_running:
            frame_bytes = cam.get_encoded_frame()
            if frame_bytes is not None:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n\r\n')
            time.sleep(0.04) # Khoảng 25 FPS cho luồng truyền nhận mượt mà
            
    return Response(gen(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/events')
def sse_events():
    """
    Kênh Server-Sent Events (SSE) đẩy dữ liệu thời gian thực dạng JSON.
    """
    def event_stream():
        cam = get_camera()
        last_alert_count = 0
        while cam.is_running:
            # Gửi dữ liệu định dạng SSE
            data = json.dumps(cam.latest_data)
            yield f"data: {data}\n\n"
            time.sleep(0.15) # Chu kỳ đẩy dữ liệu ~150ms cực nhạy
            
    return Response(event_stream(), mimetype='text/event-stream')

@app.route('/api/reset', methods=['POST'])
def reset():
    """
    API đặt lại điểm số và bộ nhớ sự kiện gian lận.
    """
    cam = get_camera()
    cam.reset_engine()
    return jsonify({"success": True, "message": "Hệ thống đã được đặt lại trạng thái bình thường!"})

@app.route('/api/toggle_ai', methods=['POST'])
def toggle_ai():
    """
    API bật/tắt các module xử lý AI linh hoạt.
    """
    cam = get_camera()
    req_data = request.json or {}
    
    if "yolo" in req_data:
        cam.yolo_enabled = bool(req_data["yolo"])
    if "mediapipe" in req_data:
        cam.mediapipe_enabled = bool(req_data["mediapipe"])
        
    return jsonify({
        "success": True,
        "yolo_enabled": cam.yolo_enabled,
        "mediapipe_enabled": cam.mediapipe_enabled
    })

@app.route('/snapshots/<path:filename>')
def serve_snapshot(filename):
    """
    Đường dẫn tĩnh để hiển thị ảnh chụp bằng chứng vi phạm.
    """
    return send_from_directory(SNAPSHOT_DIR, filename)

if __name__ == '__main__':
    # Chạy Flask Server local trên cổng 5000
    # Thiết lập threaded=True để xử lý đa luồng tốt hơn
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
