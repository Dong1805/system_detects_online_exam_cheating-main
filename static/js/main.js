// ==========================================================================
// FRONTEND REALTIME CONTROLLER & EXAM SIMULATOR
// ==========================================================================

document.addEventListener('DOMContentLoaded', () => {
    // 1. KHỞI TẠO BIẾN TOÀN CỤC & DOM ELEMENTS
    let currentQIndex = 0;
    let userAnswers = {};
    let sessionTimerSeconds = 0;
    let lastAlertTime = 0; // Để throttle âm thanh cảnh báo
    let lastAudioStatus = "NORMAL";
    
    // DOM Elements - Header & Status
    const sessionTimerEl = document.getElementById('session-timer');
    const systemStatusBadge = document.getElementById('system-status-badge');
    const systemStatusText = systemStatusBadge.querySelector('.badge-text');
    const fpsValEl = document.getElementById('fps-val');
    
    // DOM Elements - Camera & Controls
    const videoStreamImg = document.getElementById('video-stream');
    const cameraLoadingEl = document.getElementById('camera-loading');
    const toggleMediaPipe = document.getElementById('toggle-mediapipe');
    const toggleYOLO = document.getElementById('toggle-yolo');
    const btnReset = document.getElementById('btn-reset');
    
    // DOM Elements - Exam Simulator
    const questionTrackerNum = document.getElementById('current-q-num');
    const totalQNumEl = document.getElementById('total-q-num');
    const questionTextEl = document.getElementById('question-text');
    const optionsContainer = document.getElementById('options-container');
    const btnPrevQ = document.getElementById('btn-prev-q');
    const btnNextQ = document.getElementById('btn-next-q');
    const btnSubmitExam = document.getElementById('btn-submit-exam');
    
    // DOM Elements - Fraud Gauge
    const fraudScoreValEl = document.getElementById('fraud-score-val');
    const scoreRingBar = document.getElementById('score-ring-bar');
    const fraudStatusLabel = document.getElementById('fraud-status-label');
    
    // DOM Elements - Diagnostics
    const diagFace = document.getElementById('diag-face');
    const diagPoseLabel = document.getElementById('diag-pose-label');
    const diagGaze = document.getElementById('diag-gaze');
    const diagPersonCount = document.getElementById('diag-person-count');
    const diagPhone = document.getElementById('diag-phone');
    const diagEyeDist = document.getElementById('diag-eye-dist');
    const diagBook = document.getElementById('diag-book');
    const valYaw = document.getElementById('val-yaw');
    const valPitch = document.getElementById('val-pitch');
    const valRoll = document.getElementById('val-roll');
    
    // DOM Elements - Alert Timeline & Gallery
    const alertsFeed = document.getElementById('alerts-feed');
    const snapshotsContainer = document.getElementById('snapshots-container');
    const snapshotCountEl = document.getElementById('snapshot-count');
    
    // DOM Elements - Modal & Audio
    const snapshotModal = document.getElementById('snapshot-modal');
    const modalImageSrc = document.getElementById('modal-image-src');
    const modalCaptionText = document.getElementById('modal-caption-text');
    const modalCloseBtn = document.getElementById('modal-close-btn');
    const warningBeepAudio = document.getElementById('warning-beep');
    const dangerAlarmAudio = document.getElementById('danger-alarm');
    const fraudWarningOverlay = document.getElementById('fraud-warning-overlay');

    // ==========================================================================
    // 2. MÔ PHỎNG ĐỀ THI TRẮC NGHIỆM (SIMULATOR LOGIC)
    // ==========================================================================
    const mockQuestions = [
        {
            q: "Câu 1: Kiến trúc mạng nào sử dụng cơ chế chú ý (Self-Attention) để đạt hiệu năng vượt trội trong NLP và Thị giác máy tính ngày nay?",
            options: [
                "Convolutional Neural Network (CNN)",
                "Recurrent Neural Network (RNN)",
                "Transformer (GPT, BERT, ViT)",
                "Multilayer Perceptron (MLP)"
            ],
            ans: 2
        },
        {
            q: "Câu 2: Thư viện mã nguồn mở phổ biến nhất được dùng để tối ưu hóa việc phân tích ảnh thời gian thực, mở webcam và xử lý ma trận điểm ảnh trong Python là gì?",
            options: [
                "OpenCV (opencv-python)",
                "Pandas Dataframe",
                "Scikit-Learn",
                "Matplotlib Visualization"
            ],
            ans: 0
        },
        {
            q: "Câu 3: Thuật toán YOLOv8 (You Only Look Once) giải quyết bài toán cốt lõi nào trong lĩnh vực Thị giác máy tính (Computer Vision)?",
            options: [
                "Tách nền ảnh tự động (Image Segmentation)",
                "Phát hiện và định vị đối tượng bằng Bounding Box (Object Detection)",
                "Ước lượng chiều sâu bản đồ (Depth Estimation)",
                "Phân tích cảm xúc văn bản"
            ],
            ans: 1
        },
        {
            q: "Câu 4: Khi tính toán Head Pose (Góc quay đầu), phương pháp solvePnP của OpenCV giải quyết bài toán hình học nào?",
            options: [
                "Nhận diện nhãn khuôn mặt bằng Deep Learning",
                "Tính toán khoảng cách vật lý của đồng tử mắt",
                "Ước lượng tư thế xoay 3D từ tập hợp các điểm tương ứng 2D trên ảnh và mô hình 3D chuẩn",
                "Phân đoạn tế bào học"
            ],
            ans: 2
        }
    ];

    totalQNumEl.textContent = mockQuestions.length;

    function renderQuestion(index) {
        const questionData = mockQuestions[index];
        questionTrackerNum.textContent = index + 1;
        questionTextEl.textContent = questionData.q;
        optionsContainer.innerHTML = '';
        
        questionData.options.forEach((optionText, optIdx) => {
            const letter = String.fromCharCode(65 + optIdx); // A, B, C, D
            const isSelected = userAnswers[index] === optIdx;
            
            const optionItem = document.createElement('div');
            optionItem.className = `option-item ${isSelected ? 'selected' : ''}`;
            optionItem.innerHTML = `
                <div class="option-mark">${letter}</div>
                <div class="option-text">${optionText}</div>
            `;
            
            // Lắng nghe sự kiện click chọn đáp án
            optionItem.addEventListener('click', () => {
                userAnswers[index] = optIdx;
                
                // Cập nhật giao diện lựa chọn
                document.querySelectorAll('.option-item').forEach(el => el.classList.remove('selected'));
                optionItem.classList.add('selected');
            });
            
            optionsContainer.appendChild(optionItem);
        });

        // Cập nhật trạng thái nút điều hướng
        btnPrevQ.disabled = index === 0;
        btnNextQ.textContent = index === mockQuestions.length - 1 ? "Câu cuối" : "Câu tiếp ";
        if (index === mockQuestions.length - 1) {
            btnNextQ.innerHTML = `Câu cuối <i class="fa-solid fa-flag-checkered"></i>`;
        } else {
            btnNextQ.innerHTML = `Câu tiếp <i class="fa-solid fa-chevron-right"></i>`;
        }
    }

    // Điều hướng câu hỏi
    btnPrevQ.addEventListener('click', () => {
        if (currentQIndex > 0) {
            currentQIndex--;
            renderQuestion(currentQIndex);
        }
    });

    btnNextQ.addEventListener('click', () => {
        if (currentQIndex < mockQuestions.length - 1) {
            currentQIndex++;
            renderQuestion(currentQIndex);
        }
    });

    // Nộp bài thi giả lập
    btnSubmitExam.addEventListener('click', () => {
        let correctCount = 0;
        let answeredCount = 0;
        
        mockQuestions.forEach((q, idx) => {
            if (userAnswers[idx] !== undefined) {
                answeredCount++;
                if (userAnswers[idx] === q.ans) {
                    correctCount++;
                }
            }
        });
        
        alert(`🎉 NỘP BÀI THÀNH CÔNG!\n\nSố câu đã làm: ${answeredCount}/${mockQuestions.length}\nSố câu trả lời đúng: ${correctCount}/${mockQuestions.length}\nĐiểm số trắc nghiệm: ${(correctCount / mockQuestions.length) * 10}\n\nCảm ơn bạn đã trải nghiệm mô phỏng phòng thi!`);
    });

    // Render câu hỏi đầu tiên
    renderQuestion(currentQIndex);

    // ==========================================================================
    // 3. BỘ ĐẾM GIỜ LÀM BÀI (SESSION TIMER)
    // ==========================================================================
    setInterval(() => {
        sessionTimerSeconds++;
        const mins = Math.floor(sessionTimerSeconds / 60).toString().padStart(2, '0');
        const secs = (sessionTimerSeconds % 60).toString().padStart(2, '0');
        sessionTimerEl.textContent = `${mins}:${secs}`;
    }, 1000);

    // ==========================================================================
    // 4. KẾT NỐI REAL-TIME QUA SERVER-SENT EVENTS (SSE)
    // ==========================================================================
    const eventSource = new EventSource('/api/events');
    
    // Lưu trữ danh sách file snapshots để tránh render lại toàn bộ nếu không thay đổi
    let renderedSnapshots = [];
    let lastAlertTimestamp = "";

    eventSource.onmessage = function(event) {
        // Tắt loading camera nếu đang hiển thị
        if (!cameraLoadingEl.classList.contains('hidden')) {
            cameraLoadingEl.classList.add('hidden');
        }
        
        const data = JSON.parse(event.data);
        
        // 4.1 Cập nhật các chỉ số đơn giản trên HUD & Diagnostics
        fpsValEl.textContent = data.fps;
        
        if (data.face_detected) {
            diagFace.innerHTML = `<i class="fa-solid fa-circle-check"></i> Phát hiện`;
            diagFace.className = "diag-value safe";
        } else {
            diagFace.innerHTML = `<i class="fa-solid fa-circle-xmark animate-pulse"></i> KHÔNG PHÁT HIỆN`;
            diagFace.className = "diag-value alert";
        }
        
        valYaw.textContent = `${data.yaw}°`;
        valPitch.textContent = `${data.pitch}°`;
        valRoll.textContent = `${data.roll}°`;
        
        diagPoseLabel.textContent = data.head_pose_label;
        diagPoseLabel.className = `diag-value ${data.head_pose_label !== 'Normal' ? 'alert' : 'safe'}`;
        
        diagGaze.textContent = data.gaze_label;
        diagGaze.className = `diag-value ${data.gaze_label !== 'Center' ? 'alert' : 'safe'}`;
        
        const diagGazeVertical = document.getElementById('diag-gaze-vertical');
        if (diagGazeVertical) {
            diagGazeVertical.textContent = data.gaze_vertical_label;
            diagGazeVertical.className = `diag-value ${data.gaze_vertical_label !== 'Center' ? 'alert' : 'safe'}`;
        }
        
        diagPersonCount.textContent = data.person_count;
        diagPersonCount.className = `diag-value ${data.person_count > 1 ? 'alert font-bold' : 'safe'}`;
        
        if (data.phone_detected) {
            diagPhone.innerHTML = `<i class="fa-solid fa-triangle-exclamation"></i> CÓ ĐIỆN THOẠI!`;
            diagPhone.className = "diag-value alert font-bold";
        } else {
            diagPhone.innerHTML = "Không phát hiện";
            diagPhone.className = "diag-value safe";
        }
        
        // Cập nhật Khoảng cách mắt và nhãn tỷ lệ
        if (data.face_detected) {
            diagEyeDist.innerHTML = `${data.face_scale_label} (${data.eye_distance}px)`;
            diagEyeDist.className = `diag-value ${data.face_scale_label !== 'Normal' ? 'alert' : 'safe'}`;
        } else {
            diagEyeDist.innerHTML = "Normal (0px)";
            diagEyeDist.className = "diag-value safe";
        }
        
        
        // Cập nhật Phát hiện sách/tài liệu
        if (data.book_detected) {
            diagBook.innerHTML = `<i class="fa-solid fa-book"></i> CÓ TÀI LIỆU (${Math.round(data.book_confidence * 100)}%)`;
            diagBook.className = "diag-value alert font-bold";
        } else {
            diagBook.innerHTML = "Không phát hiện";
            diagBook.className = "diag-value safe";
        }

        // 4.2 Cập nhật Vòng tròn Gauge hiển thị Fraud Score
        const score = data.fraud_score;
        fraudScoreValEl.textContent = score;
        
        // Tính toán offset của SVG Ring bar (Chu vi ring r=76 là 2 * pi * 76 = 477.5)
        const circumference = 477.5;
        const offset = circumference - (score / 100) * circumference;
        scoreRingBar.style.strokeDashoffset = offset;
        
        // Thay đổi màu sắc của Gauge dựa theo mức độ vi phạm
        let scoreColor = '#00e676';
        let glowColor = 'rgba(0, 230, 118, 0.35)';
        let statusText = 'NORMAL (AN TOÀN)';
        let statusClass = 'status-green';
        
        if (score > 30 && score <= 60) {
            scoreColor = '#ff9100';
            glowColor = 'rgba(255, 145, 0, 0.35)';
            statusText = 'SUSPICIOUS (NGHI VẤN)';
            statusClass = 'status-orange';
            if (fraudWarningOverlay) fraudWarningOverlay.classList.add('hidden');
        } else if (score > 60) {
            scoreColor = '#ff1744';
            glowColor = 'rgba(255, 23, 68, 0.35)';
            statusText = 'FRAUD VIOLATION (CẢNH BÁO VI PHẠM!)';
            statusClass = 'status-red';
            if (fraudWarningOverlay) fraudWarningOverlay.classList.remove('hidden');
        } else {
            if (fraudWarningOverlay) fraudWarningOverlay.classList.add('hidden');
        }
        
        scoreRingBar.style.stroke = scoreColor;
        scoreRingBar.style.filter = `drop-shadow(0 0 6px ${glowColor})`;
        fraudStatusLabel.innerHTML = statusText;
        fraudStatusLabel.className = statusClass;
        
        // 4.3 Cập nhật Badges Trạng thái góc trên Header
        systemStatusBadge.className = 'status-badge'; // reset
        if (data.status === 'NORMAL') {
            systemStatusBadge.classList.add('normal-status');
            systemStatusText.textContent = 'NORMAL';
        } else if (data.status === 'SUSPICIOUS') {
            systemStatusBadge.classList.add('suspicious-status');
            systemStatusText.textContent = 'SUSPICIOUS';
        } else {
            systemStatusBadge.classList.add('fraud-status');
            systemStatusText.textContent = 'VIOLATION';
        }

        // 4.4 Thư viện âm thanh cảnh báo (Audio Alerts Warning) - Throttled
        const now = Date.now();
        if (data.status !== lastAudioStatus) {
            // Trạng thái vừa thay đổi
            if (data.status === 'SUSPICIOUS') {
                warningBeepAudio.play().catch(err => console.log("Lỗi chạy audio: ", err));
            } else if (data.status === 'FRAUD') {
                dangerAlarmAudio.play().catch(err => console.log("Lỗi chạy audio: ", err));
            }
            lastAudioStatus = data.status;
            lastAlertTime = now;
        } else {
            // Duy trì trạng thái nguy hiểm quá lâu $\rightarrow$ lặp lại âm thanh sau mỗi 3.5 giây
            if (data.status === 'FRAUD' && (now - lastAlertTime > 3500)) {
                dangerAlarmAudio.play().catch(err => console.log(err));
                lastAlertTime = now;
            }
        }

        // 4.5 Cập nhật Live Timeline Alerts Feed
        if (data.alerts && data.alerts.length > 0) {
            // Kiểm tra xem có cảnh báo mới phát sinh không
            const latestAlert = data.alerts[data.alerts.length - 1];
            const alertKey = latestAlert.time + "_" + latestAlert.type;
            
            if (alertKey !== lastAlertTimestamp) {
                lastAlertTimestamp = alertKey;
                
                // Xóa trạng thái trống nếu có
                const emptyAlert = alertsFeed.querySelector('.alert-empty-state');
                if (emptyAlert) emptyAlert.remove();
                
                // Render toàn bộ danh sách ngược lại (mới nhất lên trên cùng)
                alertsFeed.innerHTML = '';
                [...data.alerts].reverse().forEach(alert => {
                    const alertDiv = document.createElement('div');
                    alertDiv.className = `alert-item alert-${alert.type.toLowerCase()}`;
                    
                    let iconClass = "fa-solid fa-triangle-exclamation";
                    if (alert.type === "NO_FACE") iconClass = "fa-solid fa-user-slash";
                    if (alert.type === "LOOKING_AWAY") iconClass = "fa-solid fa-eye-slash";
                    if (alert.type === "MULTIPLE_PEOPLE") iconClass = "fa-solid fa-users";
                    if (alert.type === "CELL_PHONE") iconClass = "fa-solid fa-mobile-screen-button";
                    if (alert.type === "FACE_TOO_CLOSE") iconClass = "fa-solid fa-maximize";
                    if (alert.type === "FACE_TOO_FAR") iconClass = "fa-solid fa-minimize";
                    if (alert.type === "FACE_PARTIALLY_HIDDEN") iconClass = "fa-solid fa-user-ninja";
                    if (alert.type === "HEAD_DOWN_LONG") iconClass = "fa-solid fa-arrow-down-long";
                    if (alert.type === "FREQUENT_LOOKING_AWAY") iconClass = "fa-solid fa-arrows-spin";
                    if (alert.type === "OBJECT_NEAR_FACE") iconClass = "fa-solid fa-mask";
                    if (alert.type === "BOOK_DETECTED") iconClass = "fa-solid fa-book";
                    if (alert.type === "SCREEN_ABSENCE") iconClass = "fa-solid fa-door-open";
                    
                    alertDiv.innerHTML = `
                        <div class="alert-icon-wrapper">
                            <i class="${iconClass}"></i>
                        </div>
                        <div class="alert-details">
                            <div class="alert-desc">${alert.description}</div>
                            <div class="alert-meta"><i class="fa-regular fa-clock"></i> ${alert.time} - Hệ thống AI giám sát</div>
                        </div>
                        <div class="alert-points">${alert.score_impact}</div>
                    `;
                    alertsFeed.appendChild(alertDiv);
                });
            }
        } else {
            // Hiển thị trạng thái an toàn trống
            if (!alertsFeed.querySelector('.alert-empty-state')) {
                alertsFeed.innerHTML = `
                    <div class="alert-empty-state">
                        <i class="fa-solid fa-shield-heart icon-pulse"></i>
                        <p>Không có hành vi bất thường nào bị phát hiện.</p>
                    </div>
                `;
                lastAlertTimestamp = "";
            }
        }

        // 4.6 Cập nhật Evidence Snapshots Gallery
        if (data.snapshots && data.snapshots.length > 0) {
            snapshotCountEl.textContent = data.snapshots.length;
            
            // Lọc ra các file ảnh chưa được vẽ
            const currentFiles = data.snapshots.map(s => s.filename);
            const isDifferent = JSON.stringify(currentFiles) !== JSON.stringify(renderedSnapshots);
            
            if (isDifferent) {
                renderedSnapshots = currentFiles;
                
                // Xóa trống
                const emptyGallery = snapshotsContainer.querySelector('.snapshot-empty-state');
                if (emptyGallery) emptyGallery.remove();
                
                snapshotsContainer.innerHTML = '';
                // Vẽ ngược lại để ảnh bằng chứng mới nhất xuất hiện trước bên trái
                [...data.snapshots].reverse().forEach(snap => {
                    const snapCard = document.createElement('div');
                    snapCard.className = 'snapshot-card';
                    snapCard.innerHTML = `
                        <div class="snapshot-img-wrapper">
                            <img src="${snap.url}" alt="${snap.violation}">
                        </div>
                        <div class="snapshot-info">
                            <span class="snapshot-time"><i class="fa-solid fa-triangle-exclamation"></i> ${snap.time}</span>
                            <span class="snapshot-label">${snap.violation}</span>
                        </div>
                    `;
                    
                    // Lắng nghe click để phóng to xem bằng chứng chất lượng cao
                    snapCard.addEventListener('click', () => {
                        modalImageSrc.src = snap.url;
                        modalCaptionText.innerHTML = `<i class="fa-solid fa-triangle-exclamation text-red-500"></i> Bằng chứng vi phạm lúc <strong>${snap.time}</strong>: ${snap.violation}`;
                        snapshotModal.classList.remove('hidden');
                    });
                    
                    snapshotsContainer.appendChild(snapCard);
                });
            }
        } else {
            snapshotCountEl.textContent = "0";
            if (!snapshotsContainer.querySelector('.snapshot-empty-state')) {
                snapshotsContainer.innerHTML = `
                    <div class="snapshot-empty-state">
                        <p>Hình ảnh bằng chứng vi phạm sẽ tự động lưu và hiển thị tại đây khi điểm vi phạm tăng cao.</p>
                    </div>
                `;
                renderedSnapshots = [];
            }
        }
    };

    eventSource.onerror = function() {
        console.error("Mất kết nối kênh sự kiện SSE thời gian thực.");
        // Hiển thị lỗi chẩn đoán camera
        cameraLoadingEl.classList.remove('hidden');
        cameraLoadingEl.querySelector('p').textContent = "Lỗi kết nối kênh dữ liệu Flask SSE...";
    };

    // ==========================================================================
    // 5. EVENT LISTENERS CHO CÁC NÚT ĐIỀU KHIỂN & MODALS
    // ==========================================================================
    
    // Nút Bật/Tắt module AI
    function toggleAIModules() {
        const payload = {
            mediapipe: toggleMediaPipe.checked,
            yolo: toggleYOLO.checked
        };
        
        fetch('/api/toggle_ai', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(payload)
        })
        .then(res => res.json())
        .then(data => {
            console.log("Cấu hình AI đã cập nhật: ", data);
        })
        .catch(err => console.error("Lỗi cập nhật cấu hình AI: ", err));
    }

    toggleMediaPipe.addEventListener('change', toggleAIModules);
    toggleYOLO.addEventListener('change', toggleAIModules);

    // Nút Reset điểm số
    btnReset.addEventListener('click', () => {
        fetch('/api/reset', {
            method: 'POST'
        })
        .then(res => res.json())
        .then(data => {
            if (data.success) {
                // Clear giao diện ngay lập tức
                fraudScoreValEl.textContent = "0";
                scoreRingBar.style.strokeDashoffset = 477.5;
                scoreRingBar.style.stroke = '#00e676';
                fraudStatusLabel.textContent = 'NORMAL (AN TOÀN)';
                fraudStatusLabel.className = 'status-green';
                
                // Clear các chỉ báo chẩn đoán
                diagEyeDist.innerHTML = "Normal (0px)";
                diagEyeDist.className = "diag-value safe";
                diagBook.innerHTML = "Không phát hiện";
                diagBook.className = "diag-value safe";
                const diagGazeVertical = document.getElementById('diag-gaze-vertical');
                if (diagGazeVertical) {
                    diagGazeVertical.textContent = "Center";
                    diagGazeVertical.className = "diag-value safe";
                }
                
                alertsFeed.innerHTML = `
                    <div class="alert-empty-state">
                        <i class="fa-solid fa-shield-heart icon-pulse"></i>
                        <p>Không có hành vi bất thường nào bị phát hiện.</p>
                    </div>
                `;
                snapshotsContainer.innerHTML = `
                    <div class="snapshot-empty-state">
                        <p>Hình ảnh bằng chứng vi phạm sẽ tự động lưu và hiển thị tại đây khi điểm vi phạm tăng cao.</p>
                    </div>
                `;
                snapshotCountEl.textContent = "0";
                
                if (fraudWarningOverlay) fraudWarningOverlay.classList.add('hidden');
                
                renderedSnapshots = [];
                lastAlertTimestamp = "";
                lastAudioStatus = "NORMAL";
                
                alert("🔄 ĐÃ ĐẶT LẠI HỆ THỐNG!\n\nToàn bộ điểm số vi phạm và dữ liệu ảnh chụp bằng chứng tạm thời đã được làm sạch thành công.");
            }
        })
        .catch(err => console.error("Lỗi đặt lại hệ thống: ", err));
    });

    // Đóng Modal ảnh bằng chứng phóng to
    modalCloseBtn.addEventListener('click', () => {
        snapshotModal.classList.add('hidden');
    });

    // Đóng modal khi click ra ngoài khung ảnh
    snapshotModal.addEventListener('click', (e) => {
        if (e.target === snapshotModal) {
            snapshotModal.classList.add('hidden');
        }
    });
});
