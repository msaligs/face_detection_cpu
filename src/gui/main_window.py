"""Main PyQt6 desktop GUI window for local face enrollment and real-time recognition."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from src.config import AppConfig
from src.database import FaceDatabase
from src.enrollment import EnrollmentResult, EnrollmentStepStatus
from src.gui.video_widget import VideoPreviewWidget, bgr_to_qimage
from src.gui.workers import EnrollmentWorker, LiveRecognitionWorker
from src.pipeline import FaceRecognitionPipeline, FrameResult


class MainWindow(QMainWindow):
    """Desktop interface for webcam/video enrollment, identity management, and live recognition."""

    def __init__(self, config: AppConfig | None = None) -> None:
        super().__init__()
        self.config = config or AppConfig()
        self.database = FaceDatabase(self.config)
        self.pipeline = FaceRecognitionPipeline(self.config, self.database)

        self._live_worker: LiveRecognitionWorker | None = None
        self._enroll_worker: EnrollmentWorker | None = None

        self.setWindowTitle("Local CPU Face Recognition (YuNet + SFace)")
        self.resize(1180, 760)
        self._apply_theme()

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        self._build_live_tab()
        self._build_webcam_enroll_tab()
        self._build_video_enroll_tab()
        self._build_identities_tab()
        self._refresh_identities_table()

    def _apply_theme(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background-color: #0f141b;
                color: #e6edf3;
                font-family: "Segoe UI", "Ubuntu", sans-serif;
                font-size: 13px;
            }
            QTabWidget::pane {
                border: 1px solid #26303d;
                border-radius: 6px;
                padding: 8px;
            }
            QTabBar::tab {
                background-color: #161d26;
                color: #9fb0c4;
                padding: 9px 18px;
                margin-right: 4px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }
            QTabBar::tab:selected {
                background-color: #1f2a38;
                color: #ffffff;
                font-weight: bold;
            }
            QGroupBox {
                border: 1px solid #26303d;
                border-radius: 8px;
                margin-top: 10px;
                padding: 12px;
                font-weight: bold;
                color: #b9c7d9;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 6px;
            }
            QPushButton {
                background-color: #238636;
                color: #ffffff;
                border: none;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #2ea043; }
            QPushButton:disabled {
                background-color: #212832;
                color: #6b7685;
            }
            QPushButton#dangerBtn { background-color: #b62324; }
            QPushButton#dangerBtn:hover { background-color: #d03537; }
            QPushButton#secondaryBtn { background-color: #273241; }
            QPushButton#secondaryBtn:hover { background-color: #344356; }
            QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox {
                background-color: #161d26;
                border: 1px solid #2d3848;
                border-radius: 5px;
                padding: 6px 8px;
                color: #e6edf3;
            }
            QTableWidget {
                background-color: #131921;
                border: 1px solid #26303d;
                gridline-color: #222b37;
            }
            QHeaderView::section {
                background-color: #1a222d;
                color: #c9d5e3;
                padding: 6px;
                border: 1px solid #26303d;
            }
            QProgressBar {
                background-color: #161d26;
                border: 1px solid #2d3848;
                border-radius: 6px;
                text-align: center;
                height: 20px;
            }
            QProgressBar::chunk {
                background-color: #238636;
                border-radius: 5px;
            }
            """
        )

    # ------------------------------------------------------------------
    # Tab 1: Live Recognition
    # ------------------------------------------------------------------
    def _build_live_tab(self) -> None:
        tab = QWidget()
        root = QHBoxLayout(tab)

        # Left column: video + transport controls
        left = QVBoxLayout()
        controls = QHBoxLayout()
        self.btn_live_start = QPushButton("Start Live Recognition")
        self.btn_live_stop = QPushButton("Stop")
        self.btn_live_stop.setObjectName("dangerBtn")
        self.btn_live_stop.setEnabled(False)

        self.spin_live_cam = QSpinBox()
        self.spin_live_cam.setRange(0, 8)
        self.spin_live_cam.setValue(self.config.camera_index)
        self.spin_live_cam.setPrefix("Cam #")

        self.live_status_label = QLabel("Status: Idle")
        self.live_status_label.setStyleSheet("color: #8b9bb4; font-weight: 600;")

        controls.addWidget(self.btn_live_start)
        controls.addWidget(self.btn_live_stop)
        controls.addWidget(self.spin_live_cam)
        controls.addStretch(1)
        controls.addWidget(self.live_status_label)

        self.live_video = VideoPreviewWidget(
            "Click 'Start Live Recognition' to begin 640x480 CPU webcam inference"
        )
        left.addLayout(controls)
        left.addWidget(self.live_video, stretch=1)

        # Right column: parameters, telemetry, active tracks
        right = QVBoxLayout()
        right.setSpacing(10)

        params_group = QGroupBox("Recognition & CPU Tuning")
        params_form = QFormLayout(params_group)

        thresh_row = QHBoxLayout()
        self.slider_thresh = QSlider(Qt.Orientation.Horizontal)
        self.slider_thresh.setRange(20, 75)
        self.slider_thresh.setValue(int(round(self.config.similarity_threshold * 100)))
        self.lbl_thresh_val = QLabel(f"{self.config.similarity_threshold:.2f}")
        self.lbl_thresh_val.setMinimumWidth(38)
        thresh_row.addWidget(self.slider_thresh)
        thresh_row.addWidget(self.lbl_thresh_val)
        params_form.addRow("Cosine Threshold:", thresh_row)

        self.spin_det_interval = QSpinBox()
        self.spin_det_interval.setRange(1, 10)
        self.spin_det_interval.setValue(self.config.detect_interval)
        params_form.addRow("Detect Every N Frames:", self.spin_det_interval)

        self.spin_reembed = QSpinBox()
        self.spin_reembed.setRange(1, 30)
        self.spin_reembed.setValue(self.config.re_embed_interval)
        params_form.addRow("Re-Embed Interval:", self.spin_reembed)

        self.spin_window = QSpinBox()
        self.spin_window.setRange(1, 15)
        self.spin_window.setValue(self.config.stabilizer_window)
        params_form.addRow("Stabilizer Window:", self.spin_window)

        metrics_group = QGroupBox("Real-Time CPU Telemetry")
        metrics_form = QFormLayout(metrics_group)
        self.lbl_fps = QLabel("0.0 FPS")
        self.lbl_frame_ms = QLabel("0.0 ms")
        self.lbl_det_ms = QLabel("0.0 ms")
        self.lbl_rec_ms = QLabel("0.0 ms")
        self.lbl_trk_ms = QLabel("0.0 ms")
        self.lbl_cpu = QLabel("0.0 %")
        self.lbl_ram = QLabel("0.0 MB")
        self.lbl_enrolled_count = QLabel(str(self.pipeline.matcher.identity_count))

        metrics_form.addRow("Throughput:", self.lbl_fps)
        metrics_form.addRow("Avg Frame Time:", self.lbl_frame_ms)
        metrics_form.addRow("YuNet Detect:", self.lbl_det_ms)
        metrics_form.addRow("SFace Recognize:", self.lbl_rec_ms)
        metrics_form.addRow("LK Tracker:", self.lbl_trk_ms)
        metrics_form.addRow("Process CPU:", self.lbl_cpu)
        metrics_form.addRow("Process RAM:", self.lbl_ram)
        metrics_form.addRow("Enrolled Identities:", self.lbl_enrolled_count)

        faces_group = QGroupBox("Active Faces in Frame")
        faces_layout = QVBoxLayout(faces_group)
        self.active_faces_table = QTableWidget(0, 3)
        self.active_faces_table.setHorizontalHeaderLabels(["Track", "Identity", "Similarity"])
        self.active_faces_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self.active_faces_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        faces_layout.addWidget(self.active_faces_table)

        right.addWidget(params_group)
        right.addWidget(metrics_group)
        right.addWidget(faces_group, stretch=1)

        root.addLayout(left, stretch=3)
        root.addLayout(right, stretch=1)

        self.btn_live_start.clicked.connect(self._start_live_recognition)
        self.btn_live_stop.clicked.connect(self._stop_live_recognition)
        self.slider_thresh.valueChanged.connect(self._on_live_param_changed)
        self.spin_det_interval.valueChanged.connect(self._on_live_param_changed)
        self.spin_reembed.valueChanged.connect(self._on_live_param_changed)
        self.spin_window.valueChanged.connect(self._on_live_param_changed)

        self.tabs.addTab(tab, "Live Recognition")

    # ------------------------------------------------------------------
    # Tab 2: Webcam Enrollment (5-10s)
    # ------------------------------------------------------------------
    def _build_webcam_enroll_tab(self) -> None:
        tab = QWidget()
        root = QHBoxLayout(tab)

        left = QVBoxLayout()
        self.wc_video = VideoPreviewWidget(
            "Enter a person's name and click 'Start Webcam Enrollment'"
        )
        self.wc_progress = QProgressBar()
        self.wc_progress.setValue(0)
        self.wc_status = QLabel("Ready for 5-10s webcam enrollment.")
        left.addWidget(self.wc_video, stretch=1)
        left.addWidget(self.wc_progress)
        left.addWidget(self.wc_status)

        right = QVBoxLayout()
        form_group = QGroupBox("Webcam Enrollment Settings")
        form = QFormLayout(form_group)

        self.wc_name_input = QLineEdit()
        self.wc_name_input.setPlaceholderText("e.g. Alice Johnson")
        form.addRow("Person Name:", self.wc_name_input)

        self.wc_mode_combo = QComboBox()
        self.wc_mode_combo.addItems(["replace", "append"])
        form.addRow("If Exists:", self.wc_mode_combo)

        self.wc_duration_spin = QDoubleSpinBox()
        self.wc_duration_spin.setRange(5.0, 10.0)
        self.wc_duration_spin.setSingleStep(1.0)
        self.wc_duration_spin.setValue(self.config.webcam_enroll_seconds)
        self.wc_duration_spin.setSuffix(" s")
        form.addRow("Capture Duration:", self.wc_duration_spin)

        self.wc_cam_spin = QSpinBox()
        self.wc_cam_spin.setRange(0, 8)
        self.wc_cam_spin.setValue(self.config.camera_index)
        form.addRow("Camera Index:", self.wc_cam_spin)

        btn_row = QHBoxLayout()
        self.btn_wc_start = QPushButton("Start Webcam Enrollment")
        self.btn_wc_cancel = QPushButton("Cancel")
        self.btn_wc_cancel.setObjectName("dangerBtn")
        self.btn_wc_cancel.setEnabled(False)
        btn_row.addWidget(self.btn_wc_start)
        btn_row.addWidget(self.btn_wc_cancel)

        thumb_group = QGroupBox("Captured Representative Samples")
        self.wc_thumbs_layout = QHBoxLayout(thumb_group)
        self.wc_thumb_labels: list[QLabel] = []
        for _ in range(5):
            lbl = QLabel()
            lbl.setFixedSize(64, 64)
            lbl.setStyleSheet("background-color: #161d26; border: 1px solid #26303d;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self.wc_thumbs_layout.addWidget(lbl)
            self.wc_thumb_labels.append(lbl)

        tips = QLabel(
            "Tips:\n"
            "• Keep one person centered in good lighting.\n"
            "• Slowly turn head slightly left/right and nod gently.\n"
            "• Blurry, dark, or multi-face frames are rejected automatically."
        )
        tips.setWordWrap(True)
        tips.setStyleSheet("color: #8b9bb4;")

        right.addWidget(form_group)
        right.addLayout(btn_row)
        right.addWidget(thumb_group)
        right.addWidget(tips)
        right.addStretch(1)

        root.addLayout(left, stretch=2)
        root.addLayout(right, stretch=1)

        self.btn_wc_start.clicked.connect(self._start_webcam_enrollment)
        self.btn_wc_cancel.clicked.connect(self._cancel_enrollment)
        self.tabs.addTab(tab, "Enroll (Webcam)")

    # ------------------------------------------------------------------
    # Tab 3: Video File Enrollment (~30s)
    # ------------------------------------------------------------------
    def _build_video_enroll_tab(self) -> None:
        tab = QWidget()
        root = QHBoxLayout(tab)

        left = QVBoxLayout()
        self.vid_video = VideoPreviewWidget("Select a local video (~30s) to enroll")
        self.vid_progress = QProgressBar()
        self.vid_progress.setValue(0)
        self.vid_status = QLabel("Ready for local video enrollment.")
        left.addWidget(self.vid_video, stretch=1)
        left.addWidget(self.vid_progress)
        left.addWidget(self.vid_status)

        right = QVBoxLayout()
        form_group = QGroupBox("Video Enrollment Settings")
        form = QFormLayout(form_group)

        self.vid_name_input = QLineEdit()
        self.vid_name_input.setPlaceholderText("e.g. Bob Smith")
        form.addRow("Person Name:", self.vid_name_input)

        self.vid_mode_combo = QComboBox()
        self.vid_mode_combo.addItems(["replace", "append"])
        form.addRow("If Exists:", self.vid_mode_combo)

        path_row = QHBoxLayout()
        self.vid_path_input = QLineEdit()
        self.vid_path_input.setPlaceholderText("/path/to/enrollment_video.mp4")
        self.btn_vid_browse = QPushButton("Browse...")
        self.btn_vid_browse.setObjectName("secondaryBtn")
        path_row.addWidget(self.vid_path_input)
        path_row.addWidget(self.btn_vid_browse)
        form.addRow("Video File:", path_row)

        btn_row = QHBoxLayout()
        self.btn_vid_start = QPushButton("Start Video Enrollment")
        self.btn_vid_cancel = QPushButton("Cancel")
        self.btn_vid_cancel.setObjectName("dangerBtn")
        self.btn_vid_cancel.setEnabled(False)
        btn_row.addWidget(self.btn_vid_start)
        btn_row.addWidget(self.btn_vid_cancel)

        thumb_group = QGroupBox("Extracted Representative Samples")
        thumbs_layout = QHBoxLayout(thumb_group)
        self.vid_thumb_labels: list[QLabel] = []
        for _ in range(5):
            lbl = QLabel()
            lbl.setFixedSize(64, 64)
            lbl.setStyleSheet("background-color: #161d26; border: 1px solid #26303d;")
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            thumbs_layout.addWidget(lbl)
            self.vid_thumb_labels.append(lbl)

        right.addWidget(form_group)
        right.addLayout(btn_row)
        right.addWidget(thumb_group)
        right.addStretch(1)

        root.addLayout(left, stretch=2)
        root.addLayout(right, stretch=1)

        self.btn_vid_browse.clicked.connect(self._browse_video)
        self.btn_vid_start.clicked.connect(self._start_video_enrollment)
        self.btn_vid_cancel.clicked.connect(self._cancel_enrollment)
        self.tabs.addTab(tab, "Enroll (Video)")

    # ------------------------------------------------------------------
    # Tab 4: Manage Identities
    # ------------------------------------------------------------------
    def _build_identities_tab(self) -> None:
        tab = QWidget()
        layout = QVBoxLayout(tab)

        bar = QHBoxLayout()
        self.btn_id_refresh = QPushButton("Refresh")
        self.btn_id_refresh.setObjectName("secondaryBtn")
        self.btn_id_reenroll_wc = QPushButton("Re-enroll via Webcam")
        self.btn_id_reenroll_vid = QPushButton("Re-enroll via Video")
        self.btn_id_delete = QPushButton("Delete Selected")
        self.btn_id_delete.setObjectName("dangerBtn")

        bar.addWidget(self.btn_id_refresh)
        bar.addWidget(self.btn_id_reenroll_wc)
        bar.addWidget(self.btn_id_reenroll_vid)
        bar.addStretch(1)
        bar.addWidget(self.btn_id_delete)

        self.id_table = QTableWidget(0, 7)
        self.id_table.setHorizontalHeaderLabels(
            ["Photo", "ID", "Name", "Samples", "Avg Quality", "Source", "Updated (UTC)"]
        )
        self.id_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.id_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.id_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.id_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.id_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.id_table.horizontalHeader().setSectionResizeMode(
            1, QHeaderView.ResizeMode.ResizeToContents
        )
        self.id_table.verticalHeader().setDefaultSectionSize(62)

        layout.addLayout(bar)
        layout.addWidget(self.id_table, stretch=1)

        self.btn_id_refresh.clicked.connect(self._refresh_identities_table)
        self.btn_id_delete.clicked.connect(self._delete_selected_identity)
        self.btn_id_reenroll_wc.clicked.connect(lambda: self._jump_reenroll("webcam"))
        self.btn_id_reenroll_vid.clicked.connect(lambda: self._jump_reenroll("video"))
        self.tabs.addTab(tab, "Identities")

    # ------------------------------------------------------------------
    # Live Recognition Slots
    # ------------------------------------------------------------------
    def _start_live_recognition(self) -> None:
        if self._enroll_worker is not None and self._enroll_worker.isRunning():
            QMessageBox.warning(
                self, "Busy", "Please finish or cancel the active enrollment first."
            )
            return
        if self._live_worker is not None and self._live_worker.isRunning():
            return

        cam_idx = self.spin_live_cam.value()
        self.config.camera_index = cam_idx
        self._on_live_param_changed()

        self._live_worker = LiveRecognitionWorker(self.pipeline, camera_index=cam_idx)
        self._live_worker.frame_ready.connect(self._on_live_frame)
        self._live_worker.error_occurred.connect(self._on_live_error)
        self._live_worker.stopped_cleanly.connect(self._on_live_stopped)

        self.btn_live_start.setEnabled(False)
        self.btn_live_stop.setEnabled(True)
        self.live_status_label.setText("Status: Running (CPU)")
        self.live_status_label.setStyleSheet("color: #3fb950; font-weight: 600;")
        self._live_worker.start()

    def _stop_live_recognition(self) -> None:
        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.stop()
            self._live_worker.wait(3000)

    def _on_live_stopped(self) -> None:
        self.btn_live_start.setEnabled(True)
        self.btn_live_stop.setEnabled(False)
        self.live_status_label.setText("Status: Idle")
        self.live_status_label.setStyleSheet("color: #8b9bb4; font-weight: 600;")
        self.live_video.clear_feed()

    def _on_live_error(self, msg: str) -> None:
        self._on_live_stopped()
        QMessageBox.critical(self, "Webcam Error", msg)

    def _on_live_param_changed(self) -> None:
        thresh = self.slider_thresh.value() / 100.0
        self.lbl_thresh_val.setText(f"{thresh:.2f}")
        det_int = self.spin_det_interval.value()
        re_emb = self.spin_reembed.value()
        win = self.spin_window.value()

        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.update_runtime_params(
                similarity_threshold=thresh,
                detect_interval=det_int,
                re_embed_interval=re_emb,
                stabilizer_window=win,
            )
        else:
            self.config.similarity_threshold = thresh
            self.config.detect_interval = det_int
            self.config.re_embed_interval = re_emb
            self.config.stabilizer_window = win
            self.pipeline.tracker.update_stabilizer_params(
                win, self.config.confirm_frames, self.config.hysteresis_margin
            )

    def _on_live_frame(self, result: FrameResult) -> None:
        self.live_video.set_frame(result.annotated_frame)
        m = result.metrics
        self.lbl_fps.setText(f"{m.fps:.1f} FPS")
        self.lbl_frame_ms.setText(f"{m.frame_time_ms:.1f} ms")
        self.lbl_det_ms.setText(f"{m.detect_latency_ms:.1f} ms")
        self.lbl_rec_ms.setText(f"{m.recognize_latency_ms:.1f} ms")
        self.lbl_trk_ms.setText(f"{m.track_latency_ms:.2f} ms")
        self.lbl_cpu.setText(f"{m.cpu_percent:.1f} %")
        self.lbl_ram.setText(f"{m.ram_mb:.1f} MB")
        self.lbl_enrolled_count.setText(str(m.enrolled_identities))

        self.active_faces_table.setRowCount(len(result.faces))
        for row_idx, f in enumerate(result.faces):
            t_item = QTableWidgetItem(f"#{f.track_id}")
            n_item = QTableWidgetItem(f.name)
            s_item = QTableWidgetItem(f"{f.similarity:.3f}")
            color = QColor("#3fb950") if f.is_known else QColor("#f0883e")
            n_item.setForeground(color)
            self.active_faces_table.setItem(row_idx, 0, t_item)
            self.active_faces_table.setItem(row_idx, 1, n_item)
            self.active_faces_table.setItem(row_idx, 2, s_item)

    # ------------------------------------------------------------------
    # Enrollment Slots
    # ------------------------------------------------------------------
    def _clear_thumb_strip(self, labels: list[QLabel]) -> None:
        for lbl in labels:
            lbl.clear()

    def _push_thumb(self, labels: list[QLabel], idx: int, thumb: np.ndarray) -> None:
        if 0 <= idx < len(labels):
            pix = QPixmap.fromImage(bgr_to_qimage(thumb)).scaled(
                64,
                64,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            labels[idx].setPixmap(pix)

    def _start_webcam_enrollment(self) -> None:
        name = self.wc_name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Missing Name", "Please enter a person's name.")
            return
        if self._enroll_worker is not None and self._enroll_worker.isRunning():
            return

        # Release camera from live recognition if running
        self._stop_live_recognition()

        self._clear_thumb_strip(self.wc_thumb_labels)
        self._wc_thumb_slot = 0
        self.wc_progress.setValue(0)
        self.wc_status.setText("Starting webcam capture...")
        self.btn_wc_start.setEnabled(False)
        self.btn_wc_cancel.setEnabled(True)

        self._enroll_worker = EnrollmentWorker(
            config=self.config,
            database=self.database,
            person_name=name,
            source_kind="webcam",
            mode=self.wc_mode_combo.currentText(),
            duration_seconds=self.wc_duration_spin.value(),
            camera_index=self.wc_cam_spin.value(),
        )
        self._enroll_worker.progress_ready.connect(self._on_wc_progress)
        self._enroll_worker.finished_result.connect(self._on_wc_finished)
        self._enroll_worker.start()

    def _on_wc_progress(self, step: EnrollmentStepStatus) -> None:
        self.wc_progress.setValue(int(round(step.progress * 100)))
        self.wc_status.setText(
            f"Samples: {step.accepted_count} | {step.status_message}"
        )
        if step.frame is not None:
            self.wc_video.set_frame(step.frame)
        if step.latest_thumbnail is not None:
            self._push_thumb(
                self.wc_thumb_labels,
                self._wc_thumb_slot % len(self.wc_thumb_labels),
                step.latest_thumbnail,
            )
            self._wc_thumb_slot += 1

    def _on_wc_finished(self, res: EnrollmentResult) -> None:
        self.btn_wc_start.setEnabled(True)
        self.btn_wc_cancel.setEnabled(False)
        self.wc_progress.setValue(100 if res.success else 0)
        self.wc_status.setText(res.message)
        self.wc_video.clear_feed("Webcam enrollment finished.")
        self._post_enrollment_sync(res)

    def _browse_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select Enrollment Video",
            str(self.config.base_dir),
            "Video Files (*.mp4 *.avi *.mov *.mkv *.webm);;All Files (*)",
        )
        if path:
            self.vid_path_input.setText(path)

    def _start_video_enrollment(self) -> None:
        name = self.vid_name_input.text().strip()
        vpath = self.vid_path_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Missing Name", "Please enter a person's name.")
            return
        if not vpath or not Path(vpath).exists():
            QMessageBox.warning(self, "Invalid Video", "Please select an existing video file.")
            return
        if self._enroll_worker is not None and self._enroll_worker.isRunning():
            return

        self._clear_thumb_strip(self.vid_thumb_labels)
        self._vid_thumb_slot = 0
        self.vid_progress.setValue(0)
        self.vid_status.setText("Processing video frames...")
        self.btn_vid_start.setEnabled(False)
        self.btn_vid_cancel.setEnabled(True)

        self._enroll_worker = EnrollmentWorker(
            config=self.config,
            database=self.database,
            person_name=name,
            source_kind="video",
            mode=self.vid_mode_combo.currentText(),
            video_path=vpath,
        )
        self._enroll_worker.progress_ready.connect(self._on_vid_progress)
        self._enroll_worker.finished_result.connect(self._on_vid_finished)
        self._enroll_worker.start()

    def _on_vid_progress(self, step: EnrollmentStepStatus) -> None:
        self.vid_progress.setValue(int(round(step.progress * 100)))
        self.vid_status.setText(
            f"Samples: {step.accepted_count} | {step.status_message}"
        )
        if step.frame is not None:
            self.vid_video.set_frame(step.frame)
        if step.latest_thumbnail is not None:
            self._push_thumb(
                self.vid_thumb_labels,
                self._vid_thumb_slot % len(self.vid_thumb_labels),
                step.latest_thumbnail,
            )
            self._vid_thumb_slot += 1

    def _on_vid_finished(self, res: EnrollmentResult) -> None:
        self.btn_vid_start.setEnabled(True)
        self.btn_vid_cancel.setEnabled(False)
        self.vid_progress.setValue(100 if res.success else 0)
        self.vid_status.setText(res.message)
        self._post_enrollment_sync(res)

    def _cancel_enrollment(self) -> None:
        if self._enroll_worker is not None and self._enroll_worker.isRunning():
            self._enroll_worker.cancel()

    def _post_enrollment_sync(self, res: EnrollmentResult) -> None:
        self._refresh_identities_table()
        count = self.pipeline.reload_gallery()
        self.lbl_enrolled_count.setText(str(count))
        if self._live_worker is not None and self._live_worker.isRunning():
            self._live_worker.request_gallery_reload()
        if res.success:
            QMessageBox.information(self, "Enrollment Complete", res.message)
        else:
            QMessageBox.warning(self, "Enrollment Incomplete", res.message)

    # ------------------------------------------------------------------
    # Identity Management Slots
    # ------------------------------------------------------------------
    def _refresh_identities_table(self) -> None:
        records = self.database.list_identities()
        self.id_table.setRowCount(len(records))
        for row_idx, rec in enumerate(records):
            photo_lbl = QLabel()
            photo_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if rec.thumbnail_path and rec.thumbnail_path.exists():
                pix = QPixmap(str(rec.thumbnail_path)).scaled(
                    54,
                    54,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                photo_lbl.setPixmap(pix)
            else:
                photo_lbl.setText("N/A")
            self.id_table.setCellWidget(row_idx, 0, photo_lbl)
            self.id_table.setItem(row_idx, 1, QTableWidgetItem(str(rec.id)))
            self.id_table.setItem(row_idx, 2, QTableWidgetItem(rec.display_name))
            self.id_table.setItem(row_idx, 3, QTableWidgetItem(str(rec.sample_count)))
            self.id_table.setItem(row_idx, 4, QTableWidgetItem(f"{rec.avg_quality:.2f}"))
            self.id_table.setItem(row_idx, 5, QTableWidgetItem(rec.source_type))
            self.id_table.setItem(row_idx, 6, QTableWidgetItem(rec.updated_at))

        self.lbl_enrolled_count.setText(str(len(records)))

    def _delete_selected_identity(self) -> None:
        row = self.id_table.currentRow()
        if row < 0:
            QMessageBox.information(self, "No Selection", "Select an identity to delete.")
            return
        id_item = self.id_table.item(row, 1)
        name_item = self.id_table.item(row, 2)
        if not id_item or not name_item:
            return
        person_id = int(id_item.text())
        name = name_item.text()

        reply = QMessageBox.question(
            self,
            "Confirm Deletion",
            f"Delete '{name}' and all local embeddings/thumbnails?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        if self.database.delete_identity(person_id):
            self._refresh_identities_table()
            count = self.pipeline.reload_gallery()
            self.lbl_enrolled_count.setText(str(count))
            if self._live_worker is not None and self._live_worker.isRunning():
                self._live_worker.request_gallery_reload()

    def _jump_reenroll(self, target: str) -> None:
        row = self.id_table.currentRow()
        name = self.id_table.item(row, 2).text() if row >= 0 and self.id_table.item(row, 2) else ""
        if target == "webcam":
            if name:
                self.wc_name_input.setText(name)
            self.wc_mode_combo.setCurrentText("replace")
            self.tabs.setCurrentIndex(1)
        else:
            if name:
                self.vid_name_input.setText(name)
            self.vid_mode_combo.setCurrentText("replace")
            self.tabs.setCurrentIndex(2)

    def closeEvent(self, event) -> None:
        self._stop_live_recognition()
        if self._enroll_worker is not None and self._enroll_worker.isRunning():
            self._enroll_worker.cancel()
            self._enroll_worker.wait(3000)
        super().closeEvent(event)
