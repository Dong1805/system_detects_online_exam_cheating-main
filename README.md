# Hệ thống AI Thời Gian Thực Phát Hiện Gian Lận Thi Online Chuyên Nghiệp (AI Proctoring Web Dashboard)

Đây là đồ án tốt nghiệp / đồ án môn học hoàn chỉnh về **Hệ thống AI giám sát thi cử trực tuyến thông minh (AI Proctoring)** hoạt động thời gian thực với độ chính xác cao và trải nghiệm giao diện đỉnh cao (**WOW factor**).

Hệ thống tích hợp xử lý đa luồng (multithreading) chống lag FPS, kết hợp giữa **MediaPipe Face Mesh** (tính toán 3D Head Pose Euler, 3D Look Vector, Eye Gaze Tracking ngang/dọc) và **YOLOv8** (phát hiện điện thoại, sách/tài liệu, đếm số người). Đồng thời sử dụng bộ xử lý điểm số gian lận **Stateful Timers** lũy tiến thông minh để tránh báo động giả, hiển thị qua giao diện **Web Dashboard Glassmorphism Modern Dark Mode** cực kỳ sang trọng.

---

## 🚀 Tính năng nổi bật

1. **Webcam Real-time HUD (Độ trễ < 50ms)**: Luồng truyền tải mượt mà, tích hợp lưới Face Mesh neon mờ công nghệ cao, vòng tròn mống mắt phát sáng và trục tọa độ hướng nhìn 3D (3D Look Vector Axis) hướng thẳng từ mũi.
2. **Chuẩn hóa Góc Pose Đầu (Head Pose Euler Angle)**: Giải quyết triệt để bài toán lật trục $180^\circ$ của phép toán hình học chiếu `cv2.solvePnP` bằng bộ chuẩn hóa toán học Euler. Giúp góc xoay thẳng ổn định ở **$2.1^\circ$**, góc cúi đầu sâu gập gằm mặt xuống bàn đạt **$11.9^\circ$** (Ngưỡng cúi đầu sâu tuyệt đối đạt **$11.0^\circ$**, cúi đầu nhẹ đạt **$8.0^\circ$**).
3. **Theo dõi Ánh mắt Dọc & Bộ lọc Sụp Mi Mắt Chuyên Sâu**:
   - Sử dụng các landmarks mống mắt tinh tế (`468 - 477`) kết hợp mi trên (`159`/`386`) và mi dưới (`145`/`374`) để tính toán tỷ lệ vị trí mống mắt dọc (`Vertical Gaze Ratio`).
   - **Đặc trị lỗi sụp mi mắt**: Khi cúi đầu nhìn xuống bàn, mi mắt sẽ tự động sụp xuống làm tỷ lệ mống mắt dọc nhỏ đi giả tạo (dễ bị AI báo nhầm thành ngước nhìn `Looking Up`). Hệ thống tự động phát hiện sụp mi mắt khi đầu cúi (`pitch > 8.0` và `ratio_v < 0.35`) để ghi đè và chuyển chính xác nhãn hướng mắt dọc thành **`Looking Down`** màu đỏ.
4. **Đồng bộ hóa Ngưỡng Cảnh Báo 6.0 Giây**: Mốc thời gian phạt cho hành vi cúi đầu/nhìn xuống quá lâu (`HEAD_DOWN_LONG`) được đồng bộ hóa chuẩn **6.0 giây** cho mọi tư thế (cúi đầu sâu gập mặt, cúi đầu nhẹ không nhìn màn hình, đầu thẳng liếc mắt dọc đọc tài liệu dưới bàn).
5. **Nhận diện Đối tượng Thời gian thực (YOLOv8n)**: Định vị tức thời điện thoại di động (`cell phone`), sách/tài liệu (`book`), và cảnh báo ngay lập tức khi có người thứ hai (`person > 1`) xuất hiện. Tích hợp cơ chế phát hiện điện thoại siêu nhạy (Conf >= 60% báo động ngay lập tức 0 giây).
6. **Mạch Điểm Số Phạt Lũy Tiến & Smooth Score Decay**: Điểm số phạt biến thiên linh hoạt (0 - 100). Khi xảy ra vi phạm, điểm tăng lập tức; khi thí sinh quay lại tư thế làm bài nghiêm túc, điểm số sẽ hạ từ từ theo thời gian thực (giảm 2 điểm/frame) để tạo hiệu ứng chuyển động mượt mà.
7. **Bằng chứng snap-shots tự động (Instant Millisecond Snapshots)**: Tự động chụp lại ảnh webcam kèm nét vẽ chẩn đoán AI HUD (bounding boxes, face mesh, look vector) ngay thời điểm vi phạm, lưu trữ bằng timestamp mili-giây (`[violation]_[timestamp_mili].jpg`) không sợ ghi đè và đẩy thẳng lên giao diện web thời gian thực qua **Server-Sent Events (SSE)**.
8. **Đề thi Trắc nghiệm Giả lập (Interactive Exam Simulator)**: Widget thi trắc nghiệm giả lập 4 câu hỏi tương tác ngay trên trang, giúp buổi thuyết trình trực quan, sinh động khi người dùng vừa làm bài vừa giả lập hành vi gian lận để AI bắt lỗi trực tiếp.
9. **Khoảng chờ khởi động thông minh (Grace Period 8.0 giây)**: Cho phép thí sinh có 8 giây đầu tiên khi mở camera hoặc bấm nút Reset để ổn định tư thế ngồi tự nhiên mà không sợ bị phạt oan lập tức.

---

## 📂 Cấu trúc thư mục dự án

```text
online_exam_ai/
│
├── app.py                      # Flask App chính, quản lý đa luồng webcam nền, SSE stream và API định tuyến
├── requirements.txt            # Quản lý các thư viện phụ thuộc (Flask, OpenCV, MediaPipe, Ultralytics, NumPy)
├── README.md                   # Tài liệu hướng dẫn vận hành chuyên nghiệp này
├── huong_dan_chay.txt          # Hướng dẫn vận hành chi tiết và kịch bản demo 10 hành vi vi phạm
│
├── modules/
│   ├── __init__.py
│   ├── face_analyzer.py        # Phân tích khuôn mặt, Head Pose, Vertical Gaze, lọc sụp mi mắt (MediaPipe)
│   ├── object_detector.py      # Nhận diện điện thoại, sách/tài liệu, đếm người (YOLOv8n)
│   └── fraud_engine.py         # Bộ não điều khiển, Stateful Timers, cách tính điểm phạt và chụp ảnh snapshot
│
├── templates/
│   └── index.html              # Trang giao diện Web Dashboard Glassmorphism Modern Dark Mode
│
├── static/
│   ├── css/
│   │   └── style.css           # CSS hệ màu neon, hiệu ứng blur kính mờ, animation slide-in/pulse
│   └── js/
│       └── main.js             # Client JS kết nối SSE, cập nhật tiến trình gauge, timelines alert, audio beep
│
├── models/
│   └── yolov8n.pt              # File weights của YOLOv8n (tự động tải về khi chạy lần đầu)
│
└── snapshots/                  # Thư mục lưu trữ ảnh bằng chứng vi phạm tự động chụp
```

---

## 🛠️ Hướng dẫn cài đặt và chạy thử nghiệm

### Bước 1: Khởi động Terminal tại thư mục dự án

Mở terminal (PowerShell hoặc Command Prompt) ngay tại thư mục chứa đồ án này (`d:\PH\CNM\CK`).

### Bước 2: Kích hoạt Môi trường ảo (Virtual Environment)

- **Trên Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Trên Windows (Command Prompt - cmd):**
  ```cmd
  .\venv\Scripts\activate.bat
  ```

### Bước 3: Khởi động Flask Server

Chạy lệnh khởi động ứng dụng giám sát:

```bash
python app.py
```

_Lưu ý: Trong lần khởi động đầu tiên, hệ thống sẽ tự động tải file weights của mô hình `yolov8n.pt` về thư mục `models/` (kích thước khoảng 6MB), vui lòng giữ kết nối internet._

### Bước 4: Mở giao diện Dashboard trên Trình duyệt

Khi server báo khởi động thành công trên cổng `5000`, bạn mở trình duyệt web (Chrome, Edge, Firefox,...) và truy cập địa chỉ:

```text
http://localhost:5000
```

---

## 🎯 Danh sách 10 Hành vi vi phạm AI & Cách Demo thuyết phục Hội đồng

Để ban giám khảo bị thuyết phục hoàn toàn bởi tính thực tế và tính chính xác cao của giải thuật, hãy thực hiện theo kịch bản dưới đây:

1. **SỬ DỤNG ĐIỆN THOẠI DI ĐỘNG (CELL_PHONE) - [+70đ]**:
   - _Cách làm_: Đưa điện thoại di động lên trước webcam.
   - _Cơ chế AI HUD_: YOLOv8 detect `cell phone` Conf >= 30%. Nếu Conf >= 60% thì CẢNH BÁO TỨC THÌ (0 giây), Conf < 60% delay 0.8 giây. Giao diện nhấp nháy đỏ rực `FRAUD VIOLATION`, hú còi cảnh báo dồn dập, lưu snapshot lập tức.

2. **PHÁT HIỆN NHIỀU NGƯỜI (MULTIPLE_PEOPLE) - [+60đ]**:
   - _Cách làm_: Có người thứ hai đi vào hoặc ghé đầu vào khung hình webcam.
   - _Cơ chế AI HUD_: YOLOv8 đếm số người `person` > 1 trong 1.5 giây sẽ phạt, lưu bằng chứng có ảnh khoanh vùng đỏ.

3. **KHÔNG THẤY MẶT THÍ SINH (NO_FACE) - [+30đ]**:
   - _Cách làm_: Dùng tay che toàn bộ camera hoặc di chuyển người ra ngoài góc chụp camera.
   - _Cơ chế AI HUD_: MediaPipe mất hoàn toàn Face Mesh trong thời gian 3.0 giây sẽ kích hoạt phạt, chụp ảnh lưu bằng chứng.

4. **QUAY ĐẦU / LIẾC MẮT NGANG (LOOKING_AWAY) - [+30đ]**:
   - _Cách làm_: Quay đầu sang trái/phải quá góc 32° hoặc liếc mắt hẳn sang hai bên liên tục quá 2.0 giây.
   - _Cơ chế AI HUD_: MediaPipe Face Mesh tính Yaw >= 32° hoặc Gaze Ratio vượt ngưỡng 0.38 - 0.62 trong 2.0 giây. Điểm số phạt tăng nhẹ lên `30`, hệ thống kêu bíp báo hiệu, giao diện chuyển màu cam `SUSPICIOUS`.
   - _Lưu ý (Lọc False Positive)_: Nếu bạn quay đầu nhanh sang hai bên rồi quay lại ngay (dưới 1.5 giây), AI ghi nhận góc xoay nhưng **không phạt** giúp thí sinh mỏi cổ vận động tự nhiên thoải mái.

5. **CÚI ĐẦU / NHÌN XUỐNG DƯỚI QUÁ LÂU (HEAD_DOWN_LONG) - [+40đ]**:
   - _Cơ chế nâng cao (Dual-Threshold & Gaze-Centric)_:
     - _Demo 1 (Cúi đầu sâu)_: Cúi gằm đầu hẳn xuống bàn (đầu Pitch chuẩn hóa > 11.0°). AI bỏ qua kiểm tra mắt (chống nhiễu sụp mí đeo kính), phạt trực tiếp sau **đúng 6.0 giây**.
     - _Demo 2 (Cúi đầu nhẹ nhìn xuống bàn)_: Cúi nhẹ đầu (Pitch > 8.0°). Nhãn hướng mắt dọc chuyển sang **`Looking Down`** chính xác (nhờ bộ lọc sụp mi mắt), phạt sau **đúng 6.0 giây**.
     - _Demo 3 (Đầu thẳng liếc mắt dọc)_: Giữ đầu thẳng hướng camera nhưng liếc mắt dọc đọc tài liệu dưới bàn phím. AI nhận diện mống mắt dọc cực nhạy (`Gaze V: Looking Down`), phạt sau **đúng 6.0 giây**.
     - _Demo 4 (Cúi đầu nhẹ mắt ngước nhìn màn hình)_: Cúi nhẹ đầu nhưng mắt cố ngước lên nhìn màn hình làm bài. AI nhận diện mống mắt nằm ở dải giữa (`Gaze V: Center`), **hoàn toàn không phạt** (bảo vệ thí sinh trung thực).

6. **TẦN SUẤT QUAY ĐẦU LIÊN TỤC (FREQUENT_LOOKING_AWAY) - [+40đ]**:
   - _Cách làm_: Quay đầu ra ngoài rồi quay lại làm bài, lặp đi lặp lại liên tục $\ge 5$ lần trong vòng 60 giây.
   - _Cơ chế AI HUD_: Kích hoạt vi phạm tần suất cao, điểm phạt tăng vọt dù mỗi lần quay đều dưới ngưỡng 2 giây.

7. **MẶT QUÁ XA CAMERA (FACE_TOO_FAR) - [+25đ]**:
   - _Cách làm_: Di chuyển người lùi ra xa webcam.
   - _Cơ chế AI HUD_: Hệ thống đo khoảng cách hai mắt < 38px duy trì liên tục trong 2.0 giây sẽ phạt.

8. **VẬT THỂ NGHI NGỜ GẦN MẶT (OBJECT_NEAR_FACE) - [+50đ]**:
   - _Cách làm_: Đưa điện thoại hoặc quyển sách lại sát vùng mặt.
   - _Cơ chế AI HUD_: Hệ thống đo khoảng cách Euclid giữa tâm khuôn mặt và bounding box của phone/book < 180px duy trì trong 1.0 giây sẽ phạt lập tức.

9. **PHÁT HIỆN SÁCH / TÀI LIỆU (BOOK_DETECTED) - [+50đ]**:
   - _Cách làm_: Đưa tập tài liệu hoặc quyển sách lên trước webcam.
   - _Cơ chế AI HUD_: YOLOv8 phát hiện class `book` duy trì liên tục trong 1.5 giây sẽ phạt, chụp ảnh lưu bằng chứng.

10. **RỜI KHỎI MÀN HÌNH NHIỀU LẦN (SCREEN_ABSENCE) - [+50đ]**:
    - _Cách làm_: Cố tình di chuyển ra ngoài góc chụp camera hoặc che toàn bộ camera nhiều lần liên tiếp để trốn tránh giám sát (gây ra NO_FACE liên tiếp).
    - _Cơ chế AI HUD_: Hệ thống tích lũy số lần xảy ra trạng thái `NO_FACE` đạt $\ge 3$ lần trong toàn bộ phiên thi sẽ phạt lập tức không trễ.
---

## 🏁 Hướng dẫn nghiệm thu & Đặt lại

- **Lưu Snapshots**: Tất cả hình ảnh bằng chứng vi phạm kèm nét vẽ chẩn đoán AI HUD được lưu tự động trong thư mục `snapshots/` dưới định dạng nén JPEG dung lượng thấp, chất lượng cao.
- **Nút Reset**: Bấm nút **"Reset Điểm số"** ở dưới camera để dọn sạch toàn bộ điểm số, dọn sạch bộ sưu tập bằng chứng, tắt còi cảnh báo và đặt lại grace period khởi động. Giúp bạn chuyển sang lượt demo hành vi tiếp theo lập tức mà không phải chờ đợi.

========================================================================
