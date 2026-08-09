import time
import os
import cv2
import math
import json

class FraudEngine:
    def __init__(self):
        # Ngưỡng thời gian duy trì hành vi (giây) để chính thức kích hoạt vi phạm
        self.thresholds = {
            "NO_FACE": 3.0,
            "MULTIPLE_PEOPLE": 1.5,
            "LOOKING_AWAY": 2.0,
            "CELL_PHONE": 0.8,
            "FACE_TOO_FAR": 2.0,
            "FACE_PARTIALLY_HIDDEN": 2.0,
            "HEAD_DOWN_LONG": 6.0,
            "FREQUENT_LOOKING_AWAY": 0.0,
            "OBJECT_NEAR_FACE": 1.0,
            "BOOK_DETECTED": 1.5,
            "SCREEN_ABSENCE": 0.0
        }
        
        # Điểm phạt tương ứng cho mỗi loại vi phạm
        self.points = {
            "NO_FACE": 30,
            "MULTIPLE_PEOPLE": 60,
            "LOOKING_AWAY": 30,
            "CELL_PHONE": 70,
            "FACE_TOO_FAR": 25,
            "FACE_PARTIALLY_HIDDEN": 35,
            "HEAD_DOWN_LONG": 40,
            "FREQUENT_LOOKING_AWAY": 40,
            "OBJECT_NEAR_FACE": 50,
            "BOOK_DETECTED": 50,
            "SCREEN_ABSENCE": 50
        }
        
        # Khởi tạo bộ đếm thời gian bắt đầu hành vi (None có nghĩa là bình thường)
        self.start_timers = {k: None for k in self.thresholds}
        
        # Trạng thái vi phạm thực tế (đã vượt ngưỡng thời gian và đang hoạt động)
        self.active_violations = {k: False for k in self.thresholds}
        
        # Điểm gian lận tích lũy hiện tại (0 - 100)
        self.fraud_score = 0
        self.status = "NORMAL" # NORMAL, SUSPICIOUS, FRAUD
        
        # Lưu trữ lịch sử các sự kiện cảnh báo để gửi lên frontend
        self.alerts_history = []
        # Lưu trữ các bằng chứng ảnh chụp vi phạm
        self.snapshots = []
        
        # Quản lý cooldown chụp ảnh bằng chứng (tránh lưu trùng nhiều ảnh liên tục)
        self.last_snapshot_time = {k: 0.0 for k in self.thresholds}
        self.snapshot_cooldown = 0.0 # Chụp bằng chứng ngay lập tức mỗi khi kích hoạt vi phạm
        
        # Biến đếm tần suất quay đầu trong 60 giây
        self.looking_away_edge = False
        self.looking_away_timestamps = []
        
        # Biến đếm số lần rời khỏi màn hình
        self.no_face_edge = False
        self.no_face_count = 0
        
        # Tạo thư mục snapshots nếu chưa có
        os.makedirs("snapshots", exist_ok=True)
        
        # Thêm biến quản lý thời gian khởi tạo để tạo grace period (tránh lỗi cảnh báo ảo lúc khởi động)
        self.init_time = None
        self.grace_period = 8.0  # 8 giây để thí sinh ổn định vị trí ngồi

    def update(self, face_analysis, object_analysis, frame):
        """
        Cập nhật trạng thái vi phạm từ kết quả phân tích AI hiện tại.
        Trả về kết quả điểm số và danh sách cảnh báo.
        """
        current_time = time.time()
        
        # Khởi tạo mốc thời gian bắt đầu thực tế từ frame đầu tiên được xử lý 
        if self.init_time is None:
            self.init_time = current_time
        
        # 1. Phân loại và phân tích từng hành vi vi phạm
        # NO_FACE
        no_face_now = not face_analysis["face_detected"]
        
        # MULTIPLE_PEOPLE
        multiple_people_now = object_analysis["person_count"] > 1
        
        # FACE_PARTIALLY_HIDDEN đã loại bỏ hoàn toàn theo yêu cầu của người dùng để tránh báo động giả
        face_partially_hidden_now = False
        
        # LOOKING_AWAY: Quay đầu/liếc mắt (Yaw > 32°, Yaw < -32°, Pitch ngẩng < -12°, Gaze liếc).
        # Cúi đầu được loại trừ vì nó thuộc vi phạm HEAD_DOWN_LONG.
        head_pose = face_analysis.get("head_pose_label", "Normal")
        gaze_label = face_analysis.get("gaze_label", "Center")
        
        looking_away_now = (
            head_pose in ["Looking Left", "Looking Right"] or 
            gaze_label in ["Looking Left", "Looking Right"]
        )
        
        # CELL_PHONE
        phone_detected_now = object_analysis["phone_detected"]
        
        # BOOK_DETECTED
        book_detected_now = object_analysis.get("book_detected", False)
        
        # FACE_TOO_CLOSE đã bị loại bỏ theo yêu cầu của người dùng
        face_too_close_now = False
        
        # FACE_TOO_FAR (Khoảng cách mắt < 38px)
        face_too_far_now = face_analysis.get("face_detected", False) and face_analysis.get("face_scale_label") == "Too Far"
        
        # HEAD_DOWN_LONG (Thí sinh nhìn xuống dưới / cúi đầu quá lâu)
        gaze_v = face_analysis.get("gaze_vertical_label", "Center")
        head_pose = face_analysis.get("head_pose_label", "Normal")
        pitch = face_analysis.get("pitch", 0.0)
        
        # Xác định cúi đầu cực sâu (Pitch chuẩn hóa > 11.0°)
        # Lúc này mặt hướng hẳn xuống bàn, chắc chắn không thể nhìn màn hình, và thuật toán mắt bị nhiễu nặng
        is_deep_pitch_down = pitch > 11.0
        
        head_down_now = face_analysis.get("face_detected", False) and (
            is_deep_pitch_down or
            (head_pose == "Looking Down" and gaze_v != "Looking Up") or
            gaze_v == "Looking Down"
        )
        
        # OBJECT_NEAR_FACE (YOLO phát hiện phone/book nằm gần vùng mặt < 180px)
        object_near_face_now = False
        if face_analysis.get("face_detected", False) and face_analysis.get("face_box") is not None:
            face_box = face_analysis["face_box"]
            face_cx = (face_box[0] + face_box[2]) / 2.0
            face_cy = (face_box[1] + face_box[3]) / 2.0
            
            for det in object_analysis.get("detections", []):
                if det["label"] in ["cell phone", "book"]:
                    box = det["box"]
                    det_cx = (box[0] + box[2]) / 2.0
                    det_cy = (box[1] + box[3]) / 2.0
                    dist = math.sqrt((face_cx - det_cx)**2 + (face_cy - det_cy)**2)
                    if dist < 180.0:
                        object_near_face_now = True
                        break

        # 2. Xử lý các logic kích hoạt sườn (Edge Trigger) để đếm tần suất hành vi
        in_grace = (current_time - self.init_time < self.grace_period)
        
        # Tần suất quay đầu nhiều lần trong 60s (FREQUENT_LOOKING_AWAY)
        frequent_looking_away_now = False
        if not in_grace:
            if looking_away_now and not self.looking_away_edge:
                self.looking_away_timestamps.append(current_time)
                self.looking_away_edge = True
            elif not looking_away_now:
                self.looking_away_edge = False
                
            # Lọc timestamps cũ hơn 60 giây
            self.looking_away_timestamps = [t for t in self.looking_away_timestamps if current_time - t <= 60.0]
            if len(self.looking_away_timestamps) >= 5:
                frequent_looking_away_now = True
                
        # Rời khỏi màn hình nhiều lần (SCREEN_ABSENCE)
        screen_absence_now = False
        if not in_grace:
            if no_face_now and not self.no_face_edge:
                self.no_face_count += 1
                self.no_face_edge = True
            elif not no_face_now:
                self.no_face_edge = False
                
            if self.no_face_count >= 3:
                screen_absence_now = True

        # Gom toàn bộ trạng thái tức thời
        instant_states = {
            "NO_FACE": no_face_now,
            "MULTIPLE_PEOPLE": multiple_people_now,
            "LOOKING_AWAY": looking_away_now,
            "CELL_PHONE": phone_detected_now,
            "FACE_TOO_FAR": face_too_far_now,
            "FACE_PARTIALLY_HIDDEN": face_partially_hidden_now,
            "HEAD_DOWN_LONG": head_down_now,
            "FREQUENT_LOOKING_AWAY": frequent_looking_away_now,
            "OBJECT_NEAR_FACE": object_near_face_now,
            "BOOK_DETECTED": book_detected_now,
            "SCREEN_ABSENCE": screen_absence_now
        }
        
        # Áp dụng Grace Period lúc khởi chạy hoặc reset
        if in_grace:
            for k in instant_states:
                instant_states[k] = False
        
        # 3. Xử lý logic đồng hồ trạng thái (Stateful Timer)
        for violation_type, is_active_now in instant_states.items():
            if is_active_now:
                # Nếu hành vi vừa bắt đầu, ghi nhận thời gian
                if self.start_timers[violation_type] is None:
                    self.start_timers[violation_type] = current_time
                
                # Tính khoảng thời gian đã trôi qua
                elapsed = current_time - self.start_timers[violation_type]
                threshold = self.thresholds[violation_type]
                
                # Ngưỡng thời gian cho HEAD_DOWN_LONG được nâng cấp đồng nhất lên 6.0 giây
                if violation_type == "HEAD_DOWN_LONG":
                    threshold = 6.0
                
                # Tối ưu nhận diện điện thoại 60% conf -> Cảnh báo ngay lập tức không delay
                if violation_type == "CELL_PHONE":
                    phone_conf = object_analysis.get("phone_confidence", 0.0)
                    if phone_conf >= 0.60:
                        threshold = 0.0
                
                if elapsed >= threshold:
                    # Kích hoạt trạng thái vi phạm chính thức
                    if not self.active_violations[violation_type]:
                        self.active_violations[violation_type] = True
                        self._trigger_violation_event(violation_type, frame, current_time)
            else:
                # Reset bộ đếm khi hành vi dừng
                self.start_timers[violation_type] = None
                self.active_violations[violation_type] = False
 
        # 4. Tính toán Fraud Score dựa trên các vi phạm đang hoạt động
        active_points = 0
        active_violations_list = []
        
        for violation_type, is_active in self.active_violations.items():
            if is_active:
                active_points += self.points[violation_type]
                active_violations_list.append(violation_type)
                
        # Giới hạn điểm số tối đa 100
        target_score = min(active_points, 100)
        
        # Smooth decay (tăng ngay lập tức, giảm từ từ 2 điểm mỗi frame)
        if target_score > self.fraud_score:
            self.fraud_score = target_score
        else:
            self.fraud_score = max(self.fraud_score - 2, target_score)
            
        # Đánh giá trạng thái
        if self.fraud_score == 0:
            self.status = "NORMAL"
        elif self.fraud_score <= 30:
            self.status = "NORMAL"
        elif self.fraud_score <= 60:
            self.status = "SUSPICIOUS"
        else:
            self.status = "FRAUD"
            
        return {
            "fraud_score": self.fraud_score,
            "status": self.status,
            "active_violations": active_violations_list,
            "alerts": self.alerts_history[-10:] # Trả về tối đa 10 cảnh báo gần nhất
        }

    def _trigger_violation_event(self, violation_type, frame, current_time):
        """
        Kích hoạt sự kiện vi phạm: Ghi log timeline, chụp ảnh lưu bằng chứng.
        """
        descriptions = {
            "NO_FACE": "Không phát hiện khuôn mặt thí sinh",
            "MULTIPLE_PEOPLE": "Phát hiện nhiều người trong phòng thi",
            "LOOKING_AWAY": "Thí sinh nhìn lệch khỏi màn hình thi",
            "CELL_PHONE": "Phát hiện sử dụng điện thoại di động",
            "FACE_TOO_FAR": "Mặt thí sinh quá xa camera",
            "FACE_PARTIALLY_HIDDEN": "Khuôn mặt thí sinh bị che khuất một phần",
            "HEAD_DOWN_LONG": "Thí sinh nhìn xuống dưới / cúi đầu quá lâu",
            "FREQUENT_LOOKING_AWAY": "Thí sinh quay đầu / liếc mắt nhiều lần",
            "OBJECT_NEAR_FACE": "Phát hiện vật thể nghi vấn ở gần khuôn mặt",
            "BOOK_DETECTED": "Phát hiện sách / tài liệu trong phòng thi",
            "SCREEN_ABSENCE": "Rời khỏi màn hình nhiều lần trong phiên thi"
        }
        
        desc = descriptions.get(violation_type, "Hành vi gian lận nghi vấn")
        timestamp_str = time.strftime("%H:%M:%S", time.localtime(current_time))
        
        alert_item = {
            "time": timestamp_str,
            "type": violation_type,
            "description": desc,
            "score_impact": f"+{self.points[violation_type]}"
        }
        self.alerts_history.append(alert_item)
        
        # Chụp ảnh bằng chứng
        if current_time - self.last_snapshot_time[violation_type] >= self.snapshot_cooldown:
            self.last_snapshot_time[violation_type] = current_time
            
            snapshot_filename = f"{violation_type.lower()}_{int(current_time * 1000)}.jpg"
            snapshot_path = os.path.join("snapshots", snapshot_filename)
            
            # Lưu ảnh tức thì với HUD overlay
            cv2.imwrite(snapshot_path, frame)
            
            snapshot_info = {
                "filename": snapshot_filename,
                "url": f"/snapshots/{snapshot_filename}",
                "time": timestamp_str,
                "violation": desc
            }
            self.snapshots.append(snapshot_info)
            
            # Tự động ghi nhật ký vi phạm ra file JSON lưu trữ lâu dài vĩnh viễn
            log_path = os.path.join("snapshots", "violation_log.json")
            try:
                log_data = {
                    "session_start": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.init_time if self.init_time else current_time)),
                    "total_violations": len(self.alerts_history),
                    "alerts": self.alerts_history,
                    "snapshots": self.snapshots
                }
                with open(log_path, "w", encoding="utf-8") as f:
                    json.dump(log_data, f, ensure_ascii=False, indent=4)
            except Exception as e:
                print(f"Lỗi ghi file log JSON: {e}")

    def reset(self):
        """
        Reset hoàn toàn điểm số, bộ đếm, và danh sách vi phạm.
        """
        for k in self.start_timers:
            self.start_timers[k] = None
            self.active_violations[k] = False
            self.last_snapshot_time[k] = 0.0
            
        self.fraud_score = 0
        self.status = "NORMAL"
        self.alerts_history.clear()
        self.snapshots.clear()
        
        # Reset các biến theo dõi tần suất
        self.looking_away_edge = False
        self.looking_away_timestamps.clear()
        self.no_face_edge = False
        self.no_face_count = 0
        
        # Tránh thời gian delay grace period khi reset thủ công
        self.init_time = time.time() - self.grace_period
        
        # Xóa file log JSON cũ khi reset để bắt đầu phiên mới sạch sẽ
        log_path = os.path.join("snapshots", "violation_log.json")
        if os.path.exists(log_path):
            try:
                os.remove(log_path)
            except Exception as e:
                print(f"Lỗi xóa file log JSON khi reset: {e}")
