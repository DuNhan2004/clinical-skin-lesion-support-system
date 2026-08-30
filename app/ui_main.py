import csv
import logging
import os
import shutil
import tempfile
import time
import uuid

import cv2
from PyQt6.QtCore import QDate, Qt, QThread, pyqtSignal
from PyQt6.QtGui import QIcon, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDateEdit,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import database
from .inference import AI_Pipeline
from .paths import get_crops_dir, get_images_dir, get_resource_path
from .report_generator import generate_pdf_report
from .ui_canvas import ImageGraphicsView


class InferenceWorker(QThread):
    finished = pyqtSignal(list, float)  # list of lesion dicts, elapsed time in seconds
    error = pyqtSignal(str)

    def __init__(self, pipeline, image_path, record_id):
        super().__init__()
        self.pipeline = pipeline
        self.image_path = image_path
        self.record_id = record_id

    def run(self):
        try:
            start_time = time.time()
            logging.info("Starting initial inference pipeline...")
            boxes = self.pipeline.detect_lesions(self.image_path)
            lesions_data = []

            for i, box in enumerate(boxes):
                label, conf, vim_score = self.pipeline.classify_crop(
                    self.image_path, box, save_crop_path=None
                )

                lesion_id = int(time.time() * 1000) + i
                lesions_data.append(
                    {"id": lesion_id, "box": box, "label": label, "confidence": conf}
                )

            elapsed_time = time.time() - start_time
            self.finished.emit(lesions_data, elapsed_time)
        except Exception as e:
            logging.error(f"Inference error: {str(e)}", exc_info=True)
            self.error.emit(str(e))


class ReInferenceWorker(QThread):
    finished = pyqtSignal(
        int, list, str, float, str, float
    )  # lesion_id, box, label, conf, crop_path, elapsed_time
    error = pyqtSignal(str)

    def __init__(self, pipeline, image_path, box, lesion_id, record_id):
        super().__init__()
        self.pipeline = pipeline
        self.image_path = image_path
        self.box = box
        self.lesion_id = lesion_id
        self.record_id = record_id

    def run(self):
        try:
            start_time = time.time()
            logging.info(f"Running re-inference for box: {self.box}")
            label, conf, _ = self.pipeline.classify_crop(
                self.image_path, self.box, save_crop_path=None
            )
            elapsed_time = time.time() - start_time
            logging.info(f"Re-inference completed in {elapsed_time:.2f}s: {label} ({conf:.2f})")
            self.finished.emit(self.lesion_id, self.box, label, conf, "", elapsed_time)
        except Exception as e:
            logging.error(f"Re-inference error: {str(e)}", exc_info=True)
            self.error.emit(str(e))


class ExportDataWindow(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export Dataset")
        self.setFixedSize(400, 350)
        self.setup_ui()

    def setup_ui(self):
        layout = QVBoxLayout(self)

        self.radio_group = QButtonGroup(self)

        self.rb_week = QRadioButton("Last 1 Week")
        self.rb_month = QRadioButton("Last 1 Month")
        self.rb_year = QRadioButton("Last 1 Year")
        self.rb_all = QRadioButton("All Data Set")
        self.rb_custom = QRadioButton("Custom Date Range")

        self.rb_all.setChecked(True)

        self.radio_group.addButton(self.rb_week)
        self.radio_group.addButton(self.rb_month)
        self.radio_group.addButton(self.rb_year)
        self.radio_group.addButton(self.rb_all)
        self.radio_group.addButton(self.rb_custom)

        layout.addWidget(QLabel("Select Data Range to Export:"))
        layout.addWidget(self.rb_week)
        layout.addWidget(self.rb_month)
        layout.addWidget(self.rb_year)
        layout.addWidget(self.rb_all)
        layout.addWidget(self.rb_custom)

        self.date_layout = QFormLayout()
        self.start_date = QDateEdit(QDate.currentDate().addDays(-30))
        self.start_date.setCalendarPopup(True)
        self.end_date = QDateEdit(QDate.currentDate())
        self.end_date.setCalendarPopup(True)

        self.date_layout.addRow("Start Date:", self.start_date)
        self.date_layout.addRow("End Date:", self.end_date)

        self.date_widget = QWidget()
        self.date_widget.setLayout(self.date_layout)
        self.date_widget.setEnabled(False)

        layout.addWidget(self.date_widget)

        self.rb_custom.toggled.connect(self.date_widget.setEnabled)

        btn_export = QPushButton("Export")
        btn_export.clicked.connect(self.do_export)
        layout.addWidget(btn_export)

    def do_export(self):
        if self.rb_week.isChecked():
            start_date_str = QDate.currentDate().addDays(-7).toString("yyyy-MM-dd")
            end_date_str = QDate.currentDate().toString("yyyy-MM-dd")
        elif self.rb_month.isChecked():
            start_date_str = QDate.currentDate().addMonths(-1).toString("yyyy-MM-dd")
            end_date_str = QDate.currentDate().toString("yyyy-MM-dd")
        elif self.rb_year.isChecked():
            start_date_str = QDate.currentDate().addYears(-1).toString("yyyy-MM-dd")
            end_date_str = QDate.currentDate().toString("yyyy-MM-dd")
        elif self.rb_all.isChecked():
            start_date_str = None
            end_date_str = None
        else:
            start_date_str = self.start_date.date().toString("yyyy-MM-dd")
            end_date_str = self.end_date.date().toString("yyyy-MM-dd")

        lesions = database.get_all_approved_lesions(
            start_date=start_date_str, end_date=end_date_str
        )
        if not lesions:
            QMessageBox.warning(
                self, "Export Error", "No approved lesions found in the selected date range."
            )
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save Dataset ZIP", "Lesion_Dataset.zip", "ZIP Files (*.zip)"
        )
        if not save_path:
            return

        if save_path.endswith(".zip"):
            base_save_path = save_path[:-4]
        else:
            base_save_path = save_path

        try:
            with tempfile.TemporaryDirectory() as temp_dir:
                raw_dir = os.path.join(temp_dir, "raw_images")
                crop_dir = os.path.join(temp_dir, "crop_images")
                box_dir = os.path.join(temp_dir, "boxes")
                os.makedirs(raw_dir, exist_ok=True)
                os.makedirs(crop_dir, exist_ok=True)
                os.makedirs(box_dir, exist_ok=True)

                label_csv_path = os.path.join(temp_dir, "label.csv")
                meta_csv_path = os.path.join(temp_dir, "metadata.csv")

                record_counts = {}

                with (
                    open(label_csv_path, "w", newline="", encoding="utf-8") as flabel,
                    open(meta_csv_path, "w", newline="", encoding="utf-8") as fmeta,
                ):
                    lbl_writer = csv.writer(flabel)
                    meta_writer = csv.writer(fmeta)

                    lbl_writer.writerow(["id", "label"])
                    meta_writer.writerow(["id", "birth_date", "sex", "anatom_site"])

                    for lesion in lesions:
                        record_id = lesion["record_id"]
                        n = record_counts.get(record_id, 0)
                        record_counts[record_id] = n + 1

                        file_id = f"{record_id}_{n}"
                        final_label = lesion["final_label"]
                        raw_path = lesion["raw_image_path"]
                        crop_path = lesion["crop_image_path"]
                        final_box_json = lesion["final_box_json"]

                        if raw_path and os.path.exists(raw_path):
                            shutil.copy(raw_path, os.path.join(raw_dir, f"{file_id}.jpg"))
                        if crop_path and os.path.exists(crop_path):
                            shutil.copy(crop_path, os.path.join(crop_dir, f"{file_id}.jpg"))

                        if final_box_json:
                            with open(
                                os.path.join(box_dir, f"{file_id}.json"), "w", encoding="utf-8"
                            ) as fbox:
                                fbox.write(final_box_json)

                        lbl_writer.writerow([file_id, final_label])
                        meta_writer.writerow(
                            [file_id, lesion["birth_date"], lesion["sex"], lesion["anatom_site"]]
                        )

                feature_annotations = database.get_all_feature_annotations(
                    start_date=start_date_str, end_date=end_date_str
                )
                feature_csv_path = os.path.join(temp_dir, "feature_annotations.csv")
                with open(feature_csv_path, "w", newline="", encoding="utf-8") as ffeat:
                    feat_writer = csv.writer(ffeat)
                    feat_writer.writerow(
                        [
                            "patient_id",
                            "record_id",
                            "lesion_id",
                            "annotation_id",
                            "feature_group",
                            "feature_code",
                            "feature_name",
                            "scope",
                            "geometry_type",
                            "x_center",
                            "y_center",
                            "width",
                            "height",
                            "x1",
                            "y1",
                            "x2",
                            "y2",
                            "measurement_value",
                            "measurement_unit",
                            "selected_value",
                            "presence",
                            "source",
                            "note",
                            "created_at",
                        ]
                    )
                    for ann in feature_annotations:
                        feat_writer.writerow(
                            [
                                ann["patient_id"],
                                ann["record_id"],
                                ann["lesion_id"],
                                ann["annotation_id"],
                                ann["feature_group"],
                                ann["feature_code"],
                                ann["feature_name"],
                                ann["scope"],
                                ann.get("geometry_type"),
                                ann.get("x_center"),
                                ann.get("y_center"),
                                ann.get("width"),
                                ann.get("height"),
                                ann.get("x1"),
                                ann.get("y1"),
                                ann.get("x2"),
                                ann.get("y2"),
                                ann.get("measurement_value"),
                                ann.get("measurement_unit"),
                                ann.get("selected_value"),
                                ann.get("presence"),
                                ann["source"],
                                ann["note"],
                                ann["created_at"],
                            ]
                        )

                shutil.make_archive(base_save_path, "zip", temp_dir)
            QMessageBox.information(self, "Success", "Dataset exported successfully.")
            self.accept()
        except Exception as e:
            logging.error(f"Failed to export dataset: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "Error", f"Failed to export dataset: {e}")


class MainWindow(QMainWindow):
    def __init__(self, yolo_path, vit_path, vim_path):
        super().__init__()
        self.setWindowTitle("Clinical Decision Support System For Skin Lesion")
        self.setWindowIcon(QIcon(get_resource_path("icon.ico")))
        self.resize(1200, 800)

        self.img_save_dir = get_images_dir()
        self.crop_save_dir = get_crops_dir()

        # Ensure directories exist
        os.makedirs(self.img_save_dir, exist_ok=True)
        os.makedirs(self.crop_save_dir, exist_ok=True)

        # Initialize DB
        database.init_db()

        # Load AI Pipeline
        self.pipeline = AI_Pipeline(yolo_path, vit_path, vim_path)

        self.current_doctor_name = None
        self.current_record_id = None
        self.current_lesions = []
        self.current_image_path = None

        self.setup_ui()

    def setup_ui(self):
        self.stacked_widget = QStackedWidget()
        self.setCentralWidget(self.stacked_widget)

        self.login_page = self.create_login_page()
        self.patient_info_page = self.create_patient_info_page()
        self.diagnosis_page = self.create_diagnosis_page()

        self.stacked_widget.addWidget(self.login_page)  # Index 0
        self.stacked_widget.addWidget(self.patient_info_page)  # Index 1
        self.stacked_widget.addWidget(self.diagnosis_page)  # Index 2

        self.stacked_widget.setCurrentIndex(0)

    def create_login_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        logo_label = QLabel()
        logo_pixmap = QPixmap(get_resource_path("logo_IU.png"))
        if not logo_pixmap.isNull():
            logo_pixmap = logo_pixmap.scaled(
                200,
                200,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
            logo_label.setPixmap(logo_pixmap)
            logo_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            layout.addWidget(logo_label)

        title = QLabel("Decision Support System For Skin Lesion\nDetection and Classification")
        title.setStyleSheet("font-size: 36px; font-weight: bold; margin-bottom: 20px;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        form_layout = QFormLayout()
        self.doctor_name_input = QLineEdit()
        self.doctor_name_input.setPlaceholderText("Enter your name...")
        self.doctor_name_input.setFixedWidth(300)
        form_layout.addRow("Doctor Name:", self.doctor_name_input)

        btn_login = QPushButton("Start")
        btn_login.setFixedWidth(300)
        btn_login.clicked.connect(self.login)
        form_layout.addRow(btn_login)

        btn_export = QPushButton("Export Data")
        btn_export.setFixedWidth(300)
        btn_export.clicked.connect(self.open_export_window)
        form_layout.addRow(btn_export)

        container = QWidget()
        container.setLayout(form_layout)
        layout.addWidget(container, alignment=Qt.AlignmentFlag.AlignCenter)

        return page

    def open_export_window(self):
        dialog = ExportDataWindow(self)
        dialog.exec()

    def create_patient_info_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        title = QLabel("Patient Information")
        title.setStyleSheet("font-size: 30px; font-weight: bold; margin-bottom: 20px;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(title)

        form_group = QGroupBox("Fill Patient Details")
        form_group.setFixedWidth(400)
        form_layout = QFormLayout()

        self.patient_name_input = QLineEdit()
        self.birth_date_input = QDateEdit()
        self.birth_date_input.setCalendarPopup(True)
        self.birth_date_input.setDate(QDate.currentDate())

        self.sex_input = QComboBox()
        self.sex_input.addItems(["Male", "Female", "Other"])

        self.anatom_site_input = QComboBox()
        self.anatom_site_input.addItems(
            [
                "Unknown site",
                "Head neck",
                "Anterior torso",
                "Lower extremity",
                "Upper extremity",
                "Posterior torso",
                "Palms soles",
                "Oral genital",
                "Lateral torso",
                "Other",
            ]
        )

        form_layout.addRow("Patient Name:", self.patient_name_input)
        form_layout.addRow("Birth Date:", self.birth_date_input)
        form_layout.addRow("Sex:", self.sex_input)
        form_layout.addRow("Anatomical Site:", self.anatom_site_input)

        btn_next = QPushButton("Next: Upload and Diagnosis")
        btn_next.clicked.connect(self.start_diagnosis)
        form_layout.addRow(btn_next)

        form_group.setLayout(form_layout)
        layout.addWidget(form_group, alignment=Qt.AlignmentFlag.AlignCenter)

        btn_logout = QPushButton("End (Logout)")
        btn_logout.setFixedWidth(400)
        btn_logout.clicked.connect(self.logout)
        layout.addWidget(btn_logout, alignment=Qt.AlignmentFlag.AlignCenter)

        return page

    def create_diagnosis_page(self):
        page = QWidget()
        main_layout = QVBoxLayout(page)

        # --- HEADER ---
        header_layout = QHBoxLayout()
        self.lbl_doctor = QLabel("Logged in as Dr. ")
        self.lbl_doctor.setStyleSheet("font-size: 27px; font-weight: bold;")
        header_layout.addWidget(self.lbl_doctor)

        header_layout.addStretch()

        btn_next_patient = QPushButton("Finish and Next Patient")
        btn_next_patient.clicked.connect(self.next_patient)
        header_layout.addWidget(btn_next_patient)

        btn_logout = QPushButton("End (Logout)")
        btn_logout.clicked.connect(self.logout)
        header_layout.addWidget(btn_logout)

        main_layout.addLayout(header_layout)

        # --- BODY ---
        splitter = QSplitter(Qt.Orientation.Horizontal)
        main_layout.addWidget(splitter)

        # --- LEFT PANEL (Canvas) ---
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.canvas = ImageGraphicsView()
        self.canvas.box_modified.connect(self.on_box_modified)
        self.canvas.feature_box_drawn.connect(self.handle_feature_box_drawn)
        self.canvas.feature_line_drawn.connect(self.handle_feature_line_drawn)
        left_layout.addWidget(self.canvas)
        splitter.addWidget(left_panel)

        # --- RIGHT PANEL (Controls) ---
        self.right_tabs = QTabWidget()

        # Tab 1: Lesion Review
        lesion_review_tab = QWidget()
        right_layout = QVBoxLayout(lesion_review_tab)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # Upload Section
        upload_group = QGroupBox("Analysis")
        upload_layout = QVBoxLayout()
        self.btn_load = QPushButton("Upload Image && Analyze")
        self.btn_load.clicked.connect(self.load_image_and_analyze)
        upload_layout.addWidget(self.btn_load)

        self.btn_add_manual = QPushButton("+ Add Manual Box")
        self.btn_add_manual.setEnabled(False)
        self.btn_add_manual.clicked.connect(self.add_manual_box)
        upload_layout.addWidget(self.btn_add_manual)

        upload_group.setLayout(upload_layout)
        right_layout.addWidget(upload_group)

        # Lesion Lists (Pending & Saved)
        lists_layout = QVBoxLayout()

        pending_group = QGroupBox("Pending Detected Lesions")
        pending_layout = QVBoxLayout()
        self.table_pending = QTableWidget(0, 5)
        self.table_pending.setHorizontalHeaderLabels(
            ["Select", "ID", "Model Label", "Conf", "Status"]
        )
        self.table_pending.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_pending.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.table_pending.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table_pending.itemSelectionChanged.connect(self.on_table_selection_changed)
        pending_layout.addWidget(self.table_pending)
        pending_group.setLayout(pending_layout)
        lists_layout.addWidget(pending_group)

        saved_group = QGroupBox("Saved Results")
        saved_layout = QVBoxLayout()
        self.table_saved = QTableWidget(0, 4)
        self.table_saved.setHorizontalHeaderLabels(["Include", "ID", "Final Label", "Status"])
        self.table_saved.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_saved.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table_saved.itemSelectionChanged.connect(self.on_table_saved_selection_changed)
        saved_layout.addWidget(self.table_saved)

        self.btn_generate_report = QPushButton("Export PDF Report")
        self.btn_generate_report.setEnabled(False)
        self.btn_generate_report.clicked.connect(self.generate_report)
        saved_layout.addWidget(self.btn_generate_report)

        saved_group.setLayout(saved_layout)
        lists_layout.addWidget(saved_group)

        right_layout.addLayout(lists_layout)

        # Feedback Controls
        feedback_group = QGroupBox("Doctor Feedback (Select Pending Lesion)")
        feedback_layout = QVBoxLayout()

        btn_layout = QHBoxLayout()
        self.btn_approve = QPushButton("Approve")
        self.btn_approve.clicked.connect(self.approve_lesion)

        self.btn_fix_box = QPushButton("Fix Box")
        self.btn_fix_box.clicked.connect(self.fix_box_lesion)

        self.btn_fix_label = QPushButton("Fix Label")
        self.btn_fix_label.clicked.connect(self.fix_label_lesion)

        btn_layout.addWidget(self.btn_approve)
        btn_layout.addWidget(self.btn_fix_box)
        btn_layout.addWidget(self.btn_fix_label)
        feedback_layout.addLayout(btn_layout)

        # Correction Form
        correction_layout = QFormLayout()
        self.correct_label_input = QComboBox()
        self.correct_label_input.addItems(self.pipeline.class_names)
        self.correct_label_input.setEnabled(False)
        correction_layout.addRow("Correct Label:", self.correct_label_input)

        self.btn_save_correction = QPushButton("Save Correction")
        self.btn_save_correction.setEnabled(False)
        self.btn_save_correction.clicked.connect(self.save_correction)
        correction_layout.addRow(self.btn_save_correction)

        feedback_layout.addLayout(correction_layout)
        feedback_group.setLayout(feedback_layout)
        right_layout.addWidget(feedback_group)

        self.right_tabs.addTab(lesion_review_tab, "Lesion Review")

        # Tab 2: Feature Annotation
        feature_tab = QWidget()
        feature_layout = QVBoxLayout(feature_tab)

        # Shape Assessment Manual Section
        shape_group = QGroupBox("Shape and Measurements")
        shape_layout = QVBoxLayout()

        shape_bool_layout = QHBoxLayout()
        self.chk_asymmetry = QCheckBox("Asymmetry")
        self.chk_border = QCheckBox("Border Irregularity")
        btn_save_bools = QPushButton("Save Checkboxes")
        btn_save_bools.clicked.connect(self.save_shape_boolean_annotations)
        shape_bool_layout.addWidget(self.chk_asymmetry)
        shape_bool_layout.addWidget(self.chk_border)
        shape_bool_layout.addWidget(btn_save_bools)

        shape_line_layout = QHBoxLayout()
        btn_draw_line = QPushButton("Draw Diameter Line")
        btn_draw_line.clicked.connect(self.start_diameter_line_annotation)
        shape_line_layout.addWidget(btn_draw_line)
        shape_line_layout.addStretch()

        shape_choice_layout = QFormLayout()

        self.combo_circularity = QComboBox()
        self.combo_circularity.addItems(
            ["Round Compact", "Oval", "Irregular Shape", "Poorly Compact"]
        )
        btn_circ = QPushButton("Save")
        btn_circ.clicked.connect(
            lambda: self.save_shape_choice_annotation(
                "circularity_compactness", self.combo_circularity.currentText()
            )
        )
        hl_circ = QHBoxLayout()
        hl_circ.addWidget(self.combo_circularity)
        hl_circ.addWidget(btn_circ)

        self.combo_eccentricity = QComboBox()
        self.combo_eccentricity.addItems(
            ["Low Eccentricity", "Moderate Eccentricity", "High Eccentricity"]
        )
        btn_ecc = QPushButton("Save")
        btn_ecc.clicked.connect(
            lambda: self.save_shape_choice_annotation(
                "eccentricity", self.combo_eccentricity.currentText()
            )
        )
        hl_ecc = QHBoxLayout()
        hl_ecc.addWidget(self.combo_eccentricity)
        hl_ecc.addWidget(btn_ecc)

        shape_choice_layout.addRow("Circularity:", hl_circ)
        shape_choice_layout.addRow("Eccentricity:", hl_ecc)

        shape_layout.addLayout(shape_bool_layout)
        shape_layout.addLayout(shape_line_layout)
        shape_layout.addLayout(shape_choice_layout)
        shape_group.setLayout(shape_layout)
        feature_layout.addWidget(shape_group)

        palette_group = QGroupBox("Region Features Palette")
        palette_layout = QVBoxLayout()
        self.feature_palette_scroll = QScrollArea()
        self.feature_palette_scroll.setWidgetResizable(True)
        self.feature_palette_widget = QWidget()
        self.feature_palette_layout = QVBoxLayout(self.feature_palette_widget)
        self.load_feature_palette()
        self.feature_palette_scroll.setWidget(self.feature_palette_widget)
        palette_layout.addWidget(self.feature_palette_scroll)
        palette_group.setLayout(palette_layout)
        feature_layout.addWidget(palette_group, 2)

        table_group = QGroupBox("Saved Annotations")
        table_layout = QVBoxLayout()
        self.feature_table = QTableWidget(0, 7)
        self.feature_table.setHorizontalHeaderLabels(
            ["ID", "Group", "Feature", "Type", "Value", "Note", "Action"]
        )
        self.feature_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.feature_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        self.feature_table.horizontalHeader().setSectionResizeMode(
            6, QHeaderView.ResizeMode.ResizeToContents
        )
        self.feature_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        table_layout.addWidget(self.feature_table)
        table_group.setLayout(table_layout)
        feature_layout.addWidget(table_group, 2)

        self.right_tabs.addTab(feature_tab, "Feature Annotation")

        splitter.addWidget(self.right_tabs)
        splitter.setSizes([850, 450])

        return page

    def load_feature_palette(self):
        grouped_features = database.get_features_grouped()
        for i in reversed(range(self.feature_palette_layout.count())):
            widget = self.feature_palette_layout.itemAt(i).widget()
            if widget:
                widget.setParent(None)

        for grp_name, features in grouped_features.items():
            if grp_name in ["Shape", "Color"]:
                continue  # Shape handled manually, Color deprecated
            grp_box = QGroupBox(grp_name)
            grp_layout = QVBoxLayout()
            for f in features:
                btn = QPushButton(f["name_en"])
                btn.clicked.connect(lambda checked, feat=f: self.on_feature_clicked(feat))
                grp_layout.addWidget(btn)
            grp_box.setLayout(grp_layout)
            self.feature_palette_layout.addWidget(grp_box)
        self.feature_palette_layout.addStretch()

    def on_feature_clicked(self, feature):
        selected_rows = self.table_saved.selectedItems()
        if not selected_rows:
            QMessageBox.warning(
                self,
                "Selection Error",
                "Please select a saved lesion from the Lesion Review tab to annotate.",
            )
            return

        row = selected_rows[0].row()
        lesion_id = int(self.table_saved.item(row, 1).text())
        lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_id),
            None,
        )

        if not lesion or "db_lesion_id" not in lesion:
            QMessageBox.warning(
                self,
                "Error",
                "Selected lesion has not been properly saved to the database. Approve it first.",
            )
            return

        db_lesion_id = lesion["db_lesion_id"]

        if feature["default_scope"] == "LESION_LEVEL":
            self.show_region_feature_note_dialog(
                db_lesion_id, feature, scope="LESION_LEVEL", box=None
            )
        elif feature["default_scope"] == "REGION_BOX":
            self.canvas.enable_feature_box_mode(
                lesion_id, feature["feature_id"], feature["name_en"]
            )
            QMessageBox.information(
                self, "Draw Box", f"Please draw a bounding box for {feature['name_en']}."
            )
        else:
            reply = QMessageBox.question(
                self,
                "Scope Selection",
                f"Does '{feature['name_en']}' apply to the whole lesion (Yes) or a specific region (No)?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self.show_region_feature_note_dialog(
                    db_lesion_id, feature, scope="LESION_LEVEL", box=None
                )
            else:
                self.canvas.enable_feature_box_mode(
                    lesion_id, feature["feature_id"], feature["name_en"]
                )
                QMessageBox.information(
                    self, "Draw Box", f"Please draw a bounding box for {feature['name_en']}."
                )

    def save_shape_boolean_annotations(self):
        selected_rows = self.table_saved.selectedItems()
        if not selected_rows:
            QMessageBox.warning(
                self, "Selection Error", "Please select a saved lesion from the Lesion Review tab."
            )
            return

        row = selected_rows[0].row()
        lesion_id = int(self.table_saved.item(row, 1).text())
        lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_id),
            None,
        )
        if not lesion or "db_lesion_id" not in lesion:
            return
        db_lesion_id = lesion["db_lesion_id"]

        grouped = database.get_features_grouped()
        shape_feats = grouped.get("Shape", [])

        f_asym = next((f for f in shape_feats if f["code"] == "asymmetry"), None)
        f_border = next((f for f in shape_feats if f["code"] == "border_irregularity"), None)

        if f_asym:
            database.insert_boolean_feature_annotation(
                db_lesion_id,
                f_asym["feature_id"],
                presence=1 if self.chk_asymmetry.isChecked() else 0,
            )
        if f_border:
            database.insert_boolean_feature_annotation(
                db_lesion_id,
                f_border["feature_id"],
                presence=1 if self.chk_border.isChecked() else 0,
            )

        self.reload_feature_annotations_table(db_lesion_id)

    def start_diameter_line_annotation(self):
        selected_rows = self.table_saved.selectedItems()
        if not selected_rows:
            QMessageBox.warning(
                self, "Selection Error", "Please select a saved lesion from the Lesion Review tab."
            )
            return
        row = selected_rows[0].row()
        lesion_id = int(self.table_saved.item(row, 1).text())
        grouped = database.get_features_grouped()
        shape_feats = grouped.get("Shape", [])
        f_diam = next((f for f in shape_feats if f["code"] == "diameter_area"), None)
        if f_diam:
            self.canvas.enable_feature_line_mode(
                lesion_id, f_diam["feature_id"], "Diameter Measurement"
            )
            QMessageBox.information(
                self, "Draw Line", "Please draw a line representing the maximum diameter."
            )

    def save_shape_choice_annotation(self, code, value):
        selected_rows = self.table_saved.selectedItems()
        if not selected_rows:
            QMessageBox.warning(
                self, "Selection Error", "Please select a saved lesion from the Lesion Review tab."
            )
            return
        row = selected_rows[0].row()
        lesion_id = int(self.table_saved.item(row, 1).text())
        lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_id),
            None,
        )
        if not lesion or "db_lesion_id" not in lesion:
            return
        db_lesion_id = lesion["db_lesion_id"]

        grouped = database.get_features_grouped()
        shape_feats = grouped.get("Shape", [])
        f_choice = next((f for f in shape_feats if f["code"] == code), None)
        if f_choice:
            database.insert_choice_feature_annotation(
                db_lesion_id, f_choice["feature_id"], selected_value=value
            )
            self.reload_feature_annotations_table(db_lesion_id)

    def handle_feature_line_drawn(self, lesion_id, feature_id, coords):
        lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_id),
            None,
        )
        if not lesion or "db_lesion_id" not in lesion:
            return
        db_lesion_id = lesion["db_lesion_id"]

        grouped = database.get_features_grouped()
        feature = None
        for grp, feats in grouped.items():
            for f in feats:
                if f["feature_id"] == feature_id:
                    feature = f
                    break
        if feature:
            val, ok = QInputDialog.getDouble(
                self,
                "Measurement",
                f"Enter measurement for {feature['name_en']} in mm:",
                0,
                0,
                1000,
                2,
            )
            if ok:
                database.insert_line_measurement_annotation(
                    db_lesion_id,
                    feature["feature_id"],
                    coords[0],
                    coords[1],
                    coords[2],
                    coords[3],
                    val,
                )
                self.reload_feature_annotations_table(db_lesion_id)

    def handle_feature_box_drawn(self, lesion_id, feature_id, box):
        lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_id),
            None,
        )
        if not lesion or "db_lesion_id" not in lesion:
            return
        db_lesion_id = lesion["db_lesion_id"]

        grouped = database.get_features_grouped()
        feature = None
        for grp, feats in grouped.items():
            for f in feats:
                if f["feature_id"] == feature_id:
                    feature = f
                    break
        if feature:
            self.show_region_feature_note_dialog(db_lesion_id, feature, scope="REGION_BOX", box=box)

    def show_region_feature_note_dialog(self, db_lesion_id, feature, scope, box):
        dialog = QDialog(self)
        dialog.setWindowTitle(f"Annotate: {feature['name_en']}")
        layout = QFormLayout(dialog)

        note_edit = QLineEdit()
        layout.addRow("Note:", note_edit)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(dialog.accept)
        buttons.rejected.connect(dialog.reject)
        layout.addRow(buttons)

        if dialog.exec() == QDialog.DialogCode.Accepted:
            note = note_edit.text()
            database.insert_box_feature_annotation(
                db_lesion_id, feature["feature_id"], box=box, note=note
            )
            self.reload_feature_annotations_table(db_lesion_id)

    def reload_feature_annotations_table(self, db_lesion_id):
        anns = database.get_feature_annotations_by_lesion(db_lesion_id)
        self.feature_table.setRowCount(0)
        for ann in anns:
            row = self.feature_table.rowCount()
            self.feature_table.insertRow(row)

            val_str = ""
            g_type = ann.get("geometry_type", "NONE")
            if g_type == "BOOLEAN":
                val_str = "Yes" if ann.get("presence") else "No"
            elif g_type == "CHOICE":
                val_str = ann.get("selected_value") or ""
            elif g_type == "LINE":
                val_str = f"{ann.get('measurement_value')} {ann.get('measurement_unit', 'mm')}"

            self.feature_table.setItem(row, 0, QTableWidgetItem(str(ann["annotation_id"])))
            self.feature_table.setItem(row, 1, QTableWidgetItem(ann.get("group_name", "")))
            self.feature_table.setItem(row, 2, QTableWidgetItem(ann["name_en"]))
            self.feature_table.setItem(row, 3, QTableWidgetItem(g_type))
            self.feature_table.setItem(row, 4, QTableWidgetItem(val_str))
            self.feature_table.setItem(row, 5, QTableWidgetItem(ann["note"] or ""))

            btn_del = QPushButton("Delete")
            btn_del.clicked.connect(
                lambda checked, a_id=ann["annotation_id"], l_id=db_lesion_id: (
                    self.delete_feature_annotation(a_id, l_id)
                )
            )
            self.feature_table.setCellWidget(row, 6, btn_del)

        self.canvas.draw_feature_annotations(anns)

    def delete_feature_annotation(self, annotation_id, db_lesion_id):
        database.delete_feature_annotation(annotation_id)
        self.reload_feature_annotations_table(db_lesion_id)

    def login(self):
        name = self.doctor_name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Login Error", "Please enter your name to start the shift.")
            return

        logging.info(f"Doctor logged in: {name}")
        self.current_doctor_name = name
        self.lbl_doctor.setText(f"Logged in as Dr. {name}")
        self.stacked_widget.setCurrentIndex(1)  # Go to Patient Info

    def start_diagnosis(self):
        self.stacked_widget.setCurrentIndex(2)

    def logout(self):
        self.current_doctor_name = None
        self.doctor_name_input.clear()
        self.next_patient()  # Reset patient data
        self.stacked_widget.setCurrentIndex(0)

    def next_patient(self):
        self.patient_name_input.clear()
        self.birth_date_input.setDate(QDate.currentDate())
        self.sex_input.setCurrentIndex(0)
        self.anatom_site_input.setCurrentIndex(0)

        self.canvas.scene.clear()
        self.table_pending.setRowCount(0)
        self.table_saved.setRowCount(0)
        self.current_lesions = []
        self.current_image_path = None
        self.current_record_id = None

        self.correct_label_input.setEnabled(False)
        self.btn_save_correction.setEnabled(False)

        self.stacked_widget.setCurrentIndex(1)

    def load_image_and_analyze(self):
        filepath, _ = QFileDialog.getOpenFileName(
            self, "Open Image", "", "Images (*.png *.jpg *.jpeg)"
        )
        if not filepath:
            return

        patient_name = self.patient_name_input.text().strip()
        if not patient_name:
            patient_name = "Unknown Patient"

        birth_date_str = self.birth_date_input.date().toString("yyyy-MM-dd")
        sex = self.sex_input.currentText()
        site = self.anatom_site_input.currentText()

        self.btn_load.setEnabled(False)
        self.btn_load.setText("Analyzing...")

        filename = os.path.basename(filepath)
        dest_path = os.path.join(self.img_save_dir, filename)
        shutil.copy(filepath, dest_path)
        self.current_image_path = dest_path

        self.current_record_id = database.insert_record(
            self.current_doctor_name, patient_name, birth_date_str, sex, site, dest_path
        )

        self.canvas.load_image(dest_path)

        self.table_pending.setRowCount(0)
        self.table_saved.setRowCount(0)
        self.current_lesions = []

        self.worker = InferenceWorker(self.pipeline, dest_path, self.current_record_id)
        self.worker.finished.connect(self.on_analysis_finished)
        self.worker.error.connect(self.on_analysis_error)
        self.worker.start()

    def on_analysis_finished(self, lesions_data, elapsed_time):
        logging.info(
            f"Analysis finished. Found {len(lesions_data)} lesions in {elapsed_time:.2f}s."
        )
        self.btn_load.setEnabled(True)
        self.btn_load.setText(f"Upload Image && Analyze (Last: {elapsed_time:.2f}s)")
        self.btn_add_manual.setEnabled(True)
        self.btn_generate_report.setEnabled(True)

        for lesion in lesions_data:
            lesion["status"] = "pending"

        self.current_lesions = lesions_data
        self.canvas.draw_boxes(lesions_data)
        self.update_table_pending()

    def on_analysis_error(self, err_msg):
        self.btn_load.setEnabled(True)
        self.btn_load.setText("Upload Image && Analyze")
        QMessageBox.critical(self, "Analysis Error", f"An error occurred: {err_msg}")

    def _add_pending_row(self, lesion_id, label, conf, status_text="Pending"):
        row = self.table_pending.rowCount()
        self.table_pending.insertRow(row)

        chk = QCheckBox()
        chk_widget = QWidget()
        chk_layout = QHBoxLayout(chk_widget)
        chk_layout.addWidget(chk)
        chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chk_layout.setContentsMargins(0, 0, 0, 0)
        self.table_pending.setCellWidget(row, 0, chk_widget)

        self.table_pending.setItem(row, 1, QTableWidgetItem(str(lesion_id)))
        self.table_pending.setItem(row, 2, QTableWidgetItem(label))
        self.table_pending.setItem(row, 3, QTableWidgetItem(f"{conf:.2f}"))
        self.table_pending.setItem(row, 4, QTableWidgetItem(status_text))

    def update_table_pending(self):
        self.table_pending.setRowCount(0)
        for lesion in self.current_lesions:
            if lesion.get("status", "pending") == "pending":
                self._add_pending_row(
                    lesion["id"], lesion["label"], lesion["confidence"], "Pending"
                )

    def on_table_selection_changed(self):
        selected_rows = self.table_pending.selectedItems()
        if not selected_rows:
            return

        row = selected_rows[0].row()
        lesion_id = int(self.table_pending.item(row, 1).text())
        self.canvas.highlight_box(lesion_id)

    def get_checked_pending_lesion_ids(self):
        checked_ids = []
        for r in range(self.table_pending.rowCount()):
            widget = self.table_pending.cellWidget(r, 0)
            if widget:
                chk = widget.layout().itemAt(0).widget()
                if chk.isChecked():
                    l_id = int(self.table_pending.item(r, 1).text())
                    checked_ids.append(l_id)
        return checked_ids

    def approve_lesion(self):
        lesion_ids = self.get_checked_pending_lesion_ids()
        if not lesion_ids:
            selected_rows = self.table_pending.selectedItems()
            if selected_rows:
                row = selected_rows[0].row()
                lesion_ids = [int(self.table_pending.item(row, 1).text())]
            else:
                QMessageBox.warning(
                    self, "Selection Error", "Please tick checkboxes or select a pending lesion."
                )
                return

        for lesion_id in lesion_ids:
            lesion = next(
                (item for item in self.current_lesions if item["id"] == lesion_id),
                None,
            )
            if lesion:
                logging.info(f"Approving lesion ID: {lesion_id}")
                self.save_and_insert_lesion(lesion_id, lesion["box"], lesion["label"])
                self.move_to_saved(lesion_id, lesion["label"], "Approved")

        QMessageBox.information(self, "Success", f"Approved {len(lesion_ids)} lesion(s).")
        self.correct_label_input.setEnabled(False)
        self.btn_save_correction.setEnabled(False)

    def fix_box_lesion(self):
        lesion_ids = self.get_checked_pending_lesion_ids()
        lesion_id = None
        if lesion_ids:
            lesion_id = lesion_ids[0]
            if len(lesion_ids) > 1:
                QMessageBox.warning(
                    self,
                    "Multiple Selected",
                    "You can only fix one box at a time. Fixing the first selected one.",
                )
        else:
            selected_rows = self.table_pending.selectedItems()
            if selected_rows:
                row = selected_rows[0].row()
                lesion_id = int(self.table_pending.item(row, 1).text())
            else:
                QMessageBox.warning(self, "Selection Error", "Please select a pending lesion.")
                return

        self.canvas.enable_lesion_box_mode(lesion_id)
        QMessageBox.information(
            self,
            "Adjust Box",
            "Please draw a new bounding box on the image by clicking and dragging. The system will automatically re-analyze the new region.",
        )

    def fix_label_lesion(self):
        lesion_ids = self.get_checked_pending_lesion_ids()
        if not lesion_ids:
            selected_rows = self.table_pending.selectedItems()
            if selected_rows:
                row = selected_rows[0].row()
                lesion_ids = [int(self.table_pending.item(row, 1).text())]
            else:
                QMessageBox.warning(
                    self, "Selection Error", "Please tick checkboxes or select a pending lesion."
                )
                return

        self.correct_label_input.setEnabled(True)
        self.btn_save_correction.setEnabled(True)

        self.fixing_lesion_ids = lesion_ids

        first_lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_ids[0]),
            None,
        )
        if first_lesion:
            index = self.correct_label_input.findText(first_lesion["label"])
            if index >= 0:
                self.correct_label_input.setCurrentIndex(index)

        QMessageBox.information(
            self,
            "Adjust Label",
            f"Fixing label for {len(lesion_ids)} lesion(s). Select correct label and click 'Save Correction'.",
        )

    def on_box_modified(self, lesion_id, rect):
        w = int(rect.width())
        h = int(rect.height())
        x = int(rect.x() + w / 2)
        y = int(rect.y() + h / 2)
        box = [x, y, w, h]

        self.re_worker = ReInferenceWorker(
            self.pipeline, self.current_image_path, box, lesion_id, self.current_record_id
        )
        self.re_worker.finished.connect(self.on_reinference_finished)
        self.re_worker.error.connect(self.on_analysis_error)
        self.re_worker.start()

    def add_manual_box(self):
        self.canvas.enable_lesion_box_mode(lesion_id=None)
        QMessageBox.information(
            self,
            "Manual Box",
            "Click and drag on the image to draw a new bounding box. It will be analyzed automatically.",
        )

    def on_reinference_finished(self, lesion_id, box, label, conf, crop_path, elapsed_time):
        if lesion_id == -1:
            new_id = int(time.time() * 1000)

            self.current_lesions.append(
                {"id": new_id, "box": box, "label": label, "confidence": conf, "status": "pending"}
            )

            self._add_pending_row(new_id, label, conf, "Manual Box")
            self.canvas.draw_boxes(self.current_lesions)
            QMessageBox.information(
                self,
                "Re-analysis Complete",
                f"New manual box prediction: {label} ({elapsed_time:.2f}s).\nYou can now Approve this or Fix the Label.",
            )
            return

        for lesion in self.current_lesions:
            if lesion["id"] == lesion_id:
                lesion["box"] = box
                lesion["label"] = label
                lesion["confidence"] = conf
                break

        for row in range(self.table_pending.rowCount()):
            if int(self.table_pending.item(row, 1).text()) == lesion_id:
                self.table_pending.setItem(row, 2, QTableWidgetItem(label))
                self.table_pending.setItem(row, 3, QTableWidgetItem(f"{conf:.2f}"))
                self.table_pending.setItem(
                    row, 4, QTableWidgetItem(f"Adjusted Box ({elapsed_time:.2f}s)")
                )
                break

        index = self.correct_label_input.findText(label)
        if index >= 0:
            self.correct_label_input.setCurrentIndex(index)

        self.canvas.draw_boxes(self.current_lesions)
        QMessageBox.information(
            self,
            "Re-analysis Complete",
            f"New prediction: {label} ({elapsed_time:.2f}s).\nYou can now Approve this or Fix the Label.",
        )

    def save_and_insert_lesion(self, lesion_id, final_box, final_label):
        logging.info(f"Saving and inserting lesion {lesion_id} to database...")
        lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_id),
            None,
        )
        if not lesion:
            return

        crop_filename = f"crop_{self.current_record_id}_{uuid.uuid4().hex[:8]}.jpg"
        crop_path = os.path.join(self.crop_save_dir, crop_filename)

        image = cv2.imread(self.current_image_path)
        x_center, y_center, w, h = final_box
        x_min = max(0, int(x_center - w / 2))
        y_min = max(0, int(y_center - h / 2))
        x_max = min(image.shape[1], int(x_center + w / 2))
        y_max = min(image.shape[0], int(y_center + h / 2))

        crop = image[y_min:y_max, x_min:x_max]
        cv2.imwrite(crop_path, crop)

        db_lesion_id = database.insert_approved_lesion(
            record_id=self.current_record_id,
            crop_image_path=crop_path,
            ai_box=lesion["box"],
            ai_label=lesion["label"],
            ai_confidence=lesion["confidence"],
            final_box=final_box,
            final_label=final_label,
        )
        lesion["db_lesion_id"] = db_lesion_id

    def save_correction(self):
        if not hasattr(self, "fixing_lesion_ids") or not self.fixing_lesion_ids:
            return

        correct_label = self.correct_label_input.currentText()
        modified_boxes = self.canvas.get_modified_boxes()

        for lesion_id in self.fixing_lesion_ids:
            final_box = modified_boxes.get(lesion_id, None)
            if final_box is None:
                lesion = next(
                    (item for item in self.current_lesions if item["id"] == lesion_id),
                    None,
                )
                if lesion:
                    final_box = lesion["box"]

            if final_box:
                self.save_and_insert_lesion(lesion_id, final_box, correct_label)
                self.move_to_saved(lesion_id, correct_label, "Corrected")

        QMessageBox.information(
            self, "Success", f"Correction saved for {len(self.fixing_lesion_ids)} lesion(s)."
        )

        self.correct_label_input.setEnabled(False)
        self.btn_save_correction.setEnabled(False)
        self.fixing_lesion_ids = []

    def on_table_saved_selection_changed(self):
        selected_rows = self.table_saved.selectedItems()
        if not selected_rows:
            self.feature_table.setRowCount(0)
            self.canvas.clear_feature_boxes()
            return

        row = selected_rows[0].row()
        lesion_id = int(self.table_saved.item(row, 1).text())
        lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_id),
            None,
        )
        if lesion and "db_lesion_id" in lesion:
            self.reload_feature_annotations_table(lesion["db_lesion_id"])
            self.canvas.highlight_box(lesion_id)
            if hasattr(self, "lbl_selected_lesion"):
                self.lbl_selected_lesion.setText(f"Selected approved lesion: #{lesion_id}")
        else:
            self.feature_table.setRowCount(0)
            self.canvas.clear_feature_boxes()
            if hasattr(self, "lbl_selected_lesion"):
                self.lbl_selected_lesion.setText("No approved lesion selected")

    def move_to_saved(self, lesion_id, final_label, status):
        lesion = next(
            (item for item in self.current_lesions if item["id"] == lesion_id),
            None,
        )
        if lesion:
            lesion["status"] = "saved"

        row = self.table_saved.rowCount()
        self.table_saved.insertRow(row)

        chk = QCheckBox()
        chk.setChecked(True)
        chk_widget = QWidget()
        chk_layout = QHBoxLayout(chk_widget)
        chk_layout.addWidget(chk)
        chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chk_layout.setContentsMargins(0, 0, 0, 0)
        self.table_saved.setCellWidget(row, 0, chk_widget)

        self.table_saved.setItem(row, 1, QTableWidgetItem(str(lesion_id)))
        self.table_saved.setItem(row, 2, QTableWidgetItem(final_label))
        self.table_saved.setItem(row, 3, QTableWidgetItem(status))

        for r in range(self.table_pending.rowCount() - 1, -1, -1):
            if int(self.table_pending.item(r, 1).text()) == lesion_id:
                self.table_pending.removeRow(r)
                break

        self.canvas.draw_boxes(self.current_lesions)

    def generate_report(self):
        selected_lesions = []
        for row in range(self.table_saved.rowCount()):
            widget = self.table_saved.cellWidget(row, 0)
            if widget:
                chk = widget.layout().itemAt(0).widget()
                if chk.isChecked():
                    l_id = int(self.table_saved.item(row, 1).text())
                    final_label = self.table_saved.item(row, 2).text()

                    lesion = next(
                        (item for item in self.current_lesions if item["id"] == l_id),
                        None,
                    )
                    if lesion:
                        selected_lesions.append(
                            {
                                "id": l_id,
                                "db_lesion_id": lesion.get("db_lesion_id"),
                                "box": lesion["box"],
                                "label": final_label,
                            }
                        )

        if not selected_lesions:
            QMessageBox.warning(
                self, "Export Error", "Please select at least one lesion to include in the report."
            )
            return

        save_path, _ = QFileDialog.getSaveFileName(
            self, "Save PDF Report", "Lesion_Report.pdf", "PDF Files (*.pdf)"
        )
        if not save_path:
            return

        patient_name = self.patient_name_input.text().strip() or "Unknown Patient"
        birth_date_str = self.birth_date_input.date().toString("yyyy-MM-dd")
        sex = self.sex_input.currentText()
        site = self.anatom_site_input.currentText()

        try:
            generate_pdf_report(
                save_path,
                self.current_doctor_name,
                patient_name,
                birth_date_str,
                sex,
                site,
                self.current_image_path,
                selected_lesions,
            )
            logging.info(f"PDF successfully generated at: {save_path}")
            QMessageBox.information(self, "Success", f"Report saved successfully at:\n{save_path}")
        except Exception as e:
            logging.error(f"Failed to generate report: {str(e)}", exc_info=True)
            QMessageBox.critical(
                self, "Export Error", f"An error occurred while generating the report: {str(e)}"
            )
