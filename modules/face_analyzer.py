import cv2
import mediapipe as mp
import numpy as np
import math

class FaceAnalyzer:
    def __init__(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        # Khởi tạo Face Mesh hỗ trợ refine_landmarks để lấy mống mắt (Iris)
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Mô hình 3D khuôn mặt chuẩn (6 điểm chính để dùng solvePnP)
        # Hệ tọa độ: Nose tip là gốc (0,0,0)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Mũi (Nose tip) - Landmark 1
            (0.0, -330.0, -65.0),        # Cằm (Chin) - Landmark 152
            (-225.0, 170.0, -135.0),     # Khóe mắt ngoài trái - Landmark 33
            (225.0, 170.0, -135.0),      # Khóe mắt ngoài phải - Landmark 263
            (-150.0, -150.0, -125.0),    # Khóe miệng ngoài trái - Landmark 61
            (150.0, -150.0, -125.0)      # Khóe miệng ngoài phải - Landmark 291
        ], dtype=np.float32)

    def analyze(self, frame):
        """
        Phân tích frame ảnh để phát hiện khuôn mặt, tính toán Head Pose và hướng nhìn (Gaze).
        Trả về: (dict_results, annotated_frame)
        """
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        analysis = {
            "face_detected": False,
            "yaw": 0.0,
            "pitch": 0.0,
            "roll": 0.0,
            "head_pose_label": "Normal",
            "gaze_label": "Center",
            "gaze_vertical_label": "Center",
            "gaze_ratio_left": 0.5,
            "gaze_ratio_right": 0.5,
            "gaze_vertical_ratio_left": 0.5,
            "gaze_vertical_ratio_right": 0.5,
            "eye_distance": 0.0,
            "face_scale_label": "Normal",
            "face_box": None,
            "partially_hidden": False,
            "warning": None
        }
        
        annotated_frame = frame.copy()
        
        if not results.multi_face_landmarks:
            analysis["warning"] = "No face detected"
            return analysis, annotated_frame
        
        analysis["face_detected"] = True
        face_landmarks = results.multi_face_landmarks[0]
        
        # 0. Tính toán Bounding Box khuôn mặt
        x_coords = [lm.x * w for lm in face_landmarks.landmark]
        y_coords = [lm.y * h for lm in face_landmarks.landmark]
        face_box = [int(min(x_coords)), int(min(y_coords)), int(max(x_coords)), int(max(y_coords))]
        analysis["face_box"] = face_box
        
        # 1. Trích xuất các điểm landmark cho Head Pose (solvePnP)
        # Các chỉ số tương ứng: 1, 152, 33, 263, 61, 291
        indices = [1, 152, 33, 263, 61, 291]
        image_points = []
        
        for idx in indices:
            lm = face_landmarks.landmark[idx]
            image_points.append((lm.x * w, lm.y * h))
            
        image_points = np.array(image_points, dtype=np.float32)
        
        # Thiết lập camera matrix giả lập dựa trên kích thước ảnh
        focal_length = w
        center = (w / 2, h / 2)
        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float32)
        
        dist_coeffs = np.zeros((4, 1)) # Bỏ qua biến dạng thấu kính
        
        # Tính toán ma trận xoay (Rotation) và dịch chuyển (Translation) bằng solvePnP
        success, rotation_vector, translation_vector = cv2.solvePnP(
            self.model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        
        if success:
            # Chuyển đổi ma trận xoay thành góc Euler
            rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
            
            # Tính toán góc Yaw, Pitch, Roll
            sy = math.sqrt(rotation_matrix[0,0] * rotation_matrix[0,0] + rotation_matrix[1,0] * rotation_matrix[1,0])
            singular = sy < 1e-6
            
            if not singular:
                x = math.atan2(rotation_matrix[2,1], rotation_matrix[2,2])
                y = math.atan2(-rotation_matrix[2,0], sy)
                z = math.atan2(rotation_matrix[1,0], rotation_matrix[0,0])
            else:
                x = math.atan2(-rotation_matrix[1,2], rotation_matrix[1,1])
                y = math.atan2(-rotation_matrix[2,0], sy)
                z = 0
                
            # Đổi sang độ (Degrees)
            # Pitch: Cúi (-) / Ngẩng (+), điều chỉnh dấu để Pitch > 0 là cúi xuống
            pitch = -x * 180 / math.pi
            # Yaw: Trái (-) / Phải (+)
            yaw = y * 180 / math.pi
            # Roll: Nghiêng trái (-) / Nghiêng phải (+)
            roll = z * 180 / math.pi
            
            # Chuẩn hóa góc Pitch để loại bỏ hiện tượng lật trục 180 độ của solvePnP
            if pitch > 90:
                pitch = 180.0 - pitch
            elif pitch < -90:
                pitch = -180.0 - pitch
            
            analysis["yaw"] = round(yaw, 1)
            analysis["pitch"] = round(pitch, 1)
            analysis["roll"] = round(roll, 1)
            
            if yaw > 32:
                analysis["head_pose_label"] = "Looking Right"
            elif yaw < -32:
                analysis["head_pose_label"] = "Looking Left"
            elif pitch > 8.0:
                analysis["head_pose_label"] = "Looking Down"
            elif pitch < -12.0:
                analysis["head_pose_label"] = "Looking Up"
            else:
                analysis["head_pose_label"] = "Normal"
                
            # Vẽ trục hướng nhìn 3D (3D Look Vector Axis) từ mũi ra ngoài
            # Điểm bắt đầu là mũi, điểm kết thúc kéo dài 120 đơn vị theo trục Z
            (nose_end_point2D, _) = cv2.projectPoints(
                np.array([(0.0, 0.0, 120.0)]), rotation_vector, translation_vector, camera_matrix, dist_coeffs
            )
            
            p1 = (int(image_points[0][0]), int(image_points[0][1]))
            p2 = (int(nose_end_point2D[0][0][0]), int(nose_end_point2D[0][0][1]))
            
            # Vẽ đường vector màu neon lá cây/xanh cyan chỉ hướng nhìn
            cv2.line(annotated_frame, p1, p2, (255, 255, 0), 2)
            cv2.circle(annotated_frame, p1, 4, (0, 255, 255), -1)

        # 2. Tính toán khoảng cách hai mắt (eye_dist) và xác định độ xa gần mặt
        lm_left_eye = face_landmarks.landmark[33]
        lm_right_eye = face_landmarks.landmark[263]
        eye_dist = math.sqrt((lm_left_eye.x * w - lm_right_eye.x * w)**2 + (lm_left_eye.y * h - lm_right_eye.y * h)**2)
        analysis["eye_distance"] = round(eye_dist, 1)
        
        # Đã loại bỏ hành vi FACE_TOO_CLOSE theo yêu cầu (Chỉ giữ Too Far)
        if eye_dist < 38.0:
            analysis["face_scale_label"] = "Too Far"
        else:
            analysis["face_scale_label"] = "Normal"

        # 3. Phát hiện che mặt (Partially Hidden) - Đã loại bỏ hoàn toàn theo yêu cầu để tránh báo động giả
        analysis["partially_hidden"] = False

        # 4. Phân tích Eye Gaze (Hướng nhìn của mắt dùng Iris landmarks)
        # Sử dụng các mốc mống mắt (Iris) từ refine_landmarks (468-472 cho trái, 473-477 cho phải)
        if len(face_landmarks.landmark) >= 478:
            # Điểm trung tâm mống mắt
            left_iris_center = face_landmarks.landmark[468]
            right_iris_center = face_landmarks.landmark[473]
            
            # Khóe mắt trong và ngoài (Left Eye: 33 outer, 133 inner; Right Eye: 362 inner, 263 outer)
            left_eye_outer = face_landmarks.landmark[33]
            left_eye_inner = face_landmarks.landmark[133]
            right_eye_inner = face_landmarks.landmark[362]
            right_eye_outer = face_landmarks.landmark[263]
            
            # Điểm mi trên và mi dưới (Left Eye: 159 top, 145 bottom; Right Eye: 386 top, 374 bottom)
            left_eye_top = face_landmarks.landmark[159]
            left_eye_bottom = face_landmarks.landmark[145]
            right_eye_top = face_landmarks.landmark[386]
            right_eye_bottom = face_landmarks.landmark[374]
            
            # Tính toán tỉ lệ vị trí mống mắt (x-coordinate)
            def get_gaze_ratio(iris, inner, outer):
                total_w = abs(outer.x - inner.x)
                if total_w == 0:
                    return 0.5
                ratio = abs(iris.x - inner.x) / total_w
                return ratio
            
            # Tính toán tỉ lệ vị trí mống mắt (y-coordinate)
            def get_vertical_gaze_ratio(iris, top, bottom):
                total_h = abs(bottom.y - top.y)
                if total_h == 0:
                    return 0.5
                ratio = (iris.y - top.y) / total_h
                return ratio
            
            ratio_l = get_gaze_ratio(left_iris_center, left_eye_inner, left_eye_outer)
            ratio_r = get_gaze_ratio(right_iris_center, right_eye_inner, right_eye_outer)
            
            ratio_v_l = get_vertical_gaze_ratio(left_iris_center, left_eye_top, left_eye_bottom)
            ratio_v_r = get_vertical_gaze_ratio(right_iris_center, right_eye_top, right_eye_bottom)
            
            analysis["gaze_ratio_left"] = round(ratio_l, 2)
            analysis["gaze_ratio_right"] = round(ratio_r, 2)
            analysis["gaze_vertical_ratio_left"] = round(ratio_v_l, 2)
            analysis["gaze_vertical_ratio_right"] = round(ratio_v_r, 2)
            
            # Phân tích hướng nhìn liếc ngang
            avg_ratio = (ratio_l + ratio_r) / 2.0
            if avg_ratio < 0.38:
                analysis["gaze_label"] = "Looking Left"
            elif avg_ratio > 0.62:
                analysis["gaze_label"] = "Looking Right"
            else:
                analysis["gaze_label"] = "Center"
                
            # Phân tích hướng nhìn dọc (Tối ưu hóa ngưỡng nhạy bén hơn)
            avg_ratio_v = (ratio_v_l + ratio_v_r) / 2.0
            
            # Khắc phục hiện tượng sụp mi mắt khi cúi đầu (pitch > 8.0) báo nhầm Looking Up
            if pitch > 8.0 and avg_ratio_v < 0.35:
                analysis["gaze_vertical_label"] = "Looking Down"
            elif avg_ratio_v > 0.50:
                analysis["gaze_vertical_label"] = "Looking Down"
            elif avg_ratio_v < 0.30:
                analysis["gaze_vertical_label"] = "Looking Up"
            else:
                analysis["gaze_vertical_label"] = "Center"
                
            # Vẽ vòng tròn mống mắt mờ để HUD trông xịn sò
            for idx in range(468, 478):
                lm = face_landmarks.landmark[idx]
                cv2.circle(annotated_frame, (int(lm.x * w), int(lm.y * h)), 1, (0, 165, 255), -1)

        # 5. Vẽ Mesh mờ và tinh tế (Neon cyan) thay vì vẽ dày đặc làm che mặt
        # Chỉ vẽ một số đường viền khuôn mặt chính và mắt để tạo giao diện HUD cao cấp
        mp_drawing = mp.solutions.drawing_utils
        mp_drawing_styles = mp.solutions.drawing_styles
        
        # Vẽ các kết nối viền mặt, mắt, lông mày tinh tế
        # Chỉ vẽ viền ngoài mặt (TESSALATION mờ hoặc CONTOURS)
        mp_drawing.draw_landmarks(
            image=annotated_frame,
            landmark_list=face_landmarks,
            connections=self.mp_face_mesh.FACEMESH_CONTOURS,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_contours_style()
        )
        
        # Thêm text phân tích lên góc trên camera để hỗ trợ debug/visualize
        status_color = (0, 255, 0) if analysis["head_pose_label"] == "Normal" else (0, 165, 255)
        cv2.putText(annotated_frame, f"Head: {analysis['head_pose_label']} (Y:{analysis['yaw']} P:{analysis['pitch']})", 
                    (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        gaze_color = (0, 255, 0) if (analysis["gaze_label"] == "Center" and analysis["gaze_vertical_label"] == "Center") else (0, 165, 255)
        avg_h_gaze = round((analysis['gaze_ratio_left'] + analysis['gaze_ratio_right']) / 2.0, 2)
        avg_v_gaze = round((analysis.get('gaze_vertical_ratio_left', 0.5) + analysis.get('gaze_vertical_ratio_right', 0.5)) / 2.0, 2)
        cv2.putText(annotated_frame, f"Gaze H: {analysis['gaze_label']} ({avg_h_gaze})", 
                    (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, gaze_color, 2)
        cv2.putText(annotated_frame, f"Gaze V: {analysis['gaze_vertical_label']} ({avg_v_gaze})", 
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, gaze_color, 2)
        
        # Vẽ khoảng cách hai mắt lên HUD để sinh viên tự căn chỉnh vị trí
        scale_color = (0, 255, 0) if analysis["face_scale_label"] == "Normal" else (0, 165, 255)
        cv2.putText(annotated_frame, f"Eye Dist: {analysis['eye_distance']}px ({analysis['face_scale_label']})", 
                    (20, 105), cv2.FONT_HERSHEY_SIMPLEX, 0.6, scale_color, 2)

        return analysis, annotated_frame

    def close(self):
        self.face_mesh.close()
