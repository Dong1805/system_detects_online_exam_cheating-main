import cv2
import os
from ultralytics import YOLO

class ObjectDetector:
    def __init__(self):
        # Đảm bảo thư mục models/ tồn tại để lưu trữ weights
        os.makedirs("models", exist_ok=True)
        # Khởi tạo mô hình YOLOv8n (sẽ tự động tải xuống nếu chưa có)
        self.model_path = os.path.join("models", "yolov8n.pt")
        self.model = YOLO(self.model_path)
        
        # Thiết lập các lớp cần quan tâm (0: person, 67: cell phone, 73: book trong COCO dataset)
        self.target_classes = {0: "person", 67: "cell phone", 73: "book"}
        self.conf_thresholds = {0: 0.45, 67: 0.30, 73: 0.35} # Độ nhạy cao cho phone (30%) và book (35%)
 
    def detect(self, frame):
        """
        Nhận diện đối tượng trong frame ảnh và lọc ra người, điện thoại cùng sách/tài liệu.
        Trả về: (dict_results, annotated_frame)
        """
        # Dự đoán bằng YOLOv8n, chạy trên CPU/GPU mượt mà
        results = self.model(frame, verbose=False)[0]
        
        detections = []
        person_count = 0
        phone_detected = False
        max_phone_conf = 0.0
        book_detected = False
        max_book_conf = 0.0
        
        annotated_frame = frame.copy()
        h, w, _ = frame.shape
        
        for box in results.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            
            # Chỉ lọc ra các lớp person, cell phone, và book
            if cls_id in self.target_classes:
                target_name = self.target_classes[cls_id]
                threshold = self.conf_thresholds[cls_id]
                
                if conf >= threshold:
                    # Lấy tọa độ bounding box
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    
                    # Cập nhật số lượng và thiết lập màu vẽ tương ứng
                    if target_name == "person":
                        person_count += 1
                        # Màu vẽ cho người (Neon xanh cyan)
                        color = (255, 255, 0) 
                    elif target_name == "cell phone":
                        phone_detected = True
                        if conf > max_phone_conf:
                            max_phone_conf = conf
                        # Màu vẽ cho điện thoại (Neon đỏ rực)
                        color = (0, 0, 255)
                    else: # book
                        book_detected = True
                        if conf > max_book_conf:
                            max_book_conf = conf
                        # Màu vẽ cho sách (Neon cam sáng)
                        color = (0, 145, 255)
                    
                    detections.append({
                        "class_id": cls_id,
                        "label": target_name,
                        "confidence": round(conf, 2),
                        "box": [x1, y1, x2, y2]
                    })
                    
                    # Vẽ bounding box lên frame
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    # Vẽ label sang xịn mịn
                    label_text = f"{target_name} {int(conf * 100)}%"
                    (text_w, text_h), baseline = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    
                    # Nền label
                    cv2.rectangle(annotated_frame, (x1, y1 - text_h - 6), (x1 + text_w + 10, y1), color, -1)
                    # Text label màu trắng
                    cv2.putText(annotated_frame, label_text, (x1 + 5, y1 - 4), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Thêm text tổng quan lên HUD
        hud_text = f"Objects: {person_count} person(s)"
        if phone_detected:
            hud_text += f" | PHONE ({int(max_phone_conf * 100)}%)!"
        if book_detected:
            hud_text += f" | BOOK ({int(max_book_conf * 100)}%)!"
            
        text_color = (0, 0, 255) if phone_detected or person_count > 1 or book_detected else (255, 255, 0)
        cv2.putText(annotated_frame, hud_text, (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
        
        analysis = {
            "detections": detections,
            "person_count": person_count,
            "phone_detected": phone_detected,
            "phone_confidence": round(max_phone_conf, 2),
            "book_detected": book_detected,
            "book_confidence": round(max_book_conf, 2)
        }
        
        return analysis, annotated_frame
