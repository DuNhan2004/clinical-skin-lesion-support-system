import os
import shutil
import json
import logging
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QPushButton,
    QLabel, QLineEdit, QComboBox, QFileDialog, QTableWidget, QTableWidgetItem,
    QHeaderView, QMessageBox, QSplitter, QGroupBox, QFormLayout, QStackedWidget,
    QDateEdit
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal, QDate

from app.ui_canvas import ImageGraphicsView
from app import database
from app.inference import AI_Pipeline

class InferenceWorker(QThread):
    finished = pyqtSignal(list, float) # list of lesion dicts, elapsed time in seconds
    error = pyqtSignal(str)
    
    def __init__(self, pipeline, image_path, record_id):
        super().__init__()
        self.pipeline = pipeline
        self.image_path = image_path
        self.record_id = record_id
        
    def run(self):
        try:
            import time
            start_time = time.time()
            logging.info("Starting initial inference pipeline...")
            boxes = self.pipeline.detect_lesions(self.image_path)
            lesions_data = []
            
            for i, box in enumerate(boxes):
                label, conf, vim_score = self.pipeline.classify_crop(self.image_path, box, save_crop_path=None)
                
                lesion_id = int(time.time() * 1000) + i
                lesions_data.append({
                    'id': lesion_id,
                    'box': box,
                    'label': label,
                    'confidence': conf
                })
            
            elapsed_time = time.time() - start_time
            self.finished.emit(lesions_data, elapsed_time)
        except Exception as e:
            logging.error(f"Inference error: {str(e)}", exc_info=True)
            self.error.emit(str(e))

class ReInferenceWorker(QThread):
    finished = pyqtSignal(int, list, str, float, str, float) # lesion_id, box, label, conf, crop_path, elapsed_time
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
            import time
            start_time = time.time()
            logging.info(f"Running re-inference for box: {self.box}")
            label, conf, _ = self.pipeline.classify_crop(self.image_path, self.box, save_crop_path=None)
            elapsed_time = time.time() - start_time
            logging.info(f"Re-inference completed in {elapsed_time:.2f}s: {label} ({conf:.2f})")
            self.finished.emit(self.lesion_id, self.box, label, conf, "", elapsed_time)
        except Exception as e:
            logging.error(f"Re-inference error: {str(e)}", exc_info=True)
            self.error.emit(str(e))


class MainWindow(QMainWindow):
    def __init__(self, yolo_path, vit_path, vim_path):
        super().__init__()
        self.setWindowTitle("Medical Image AI - Lesion Analysis")
        self.resize(1300, 850)
        
        # Initialize DB
        database.init_db()
        
        # Ensure directories exist
        os.makedirs(os.path.join(os.getcwd(), 'app', 'data', 'images'), exist_ok=True)
        os.makedirs(os.path.join(os.getcwd(), 'app', 'data', 'crops'), exist_ok=True)
        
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
        
        self.stacked_widget.addWidget(self.login_page)          # Index 0
        self.stacked_widget.addWidget(self.patient_info_page)   # Index 1
        self.stacked_widget.addWidget(self.diagnosis_page)      # Index 2
        
        self.stacked_widget.setCurrentIndex(0)
        
    def create_login_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        title = QLabel("Decision Support System For Skin Lesion Detection and Classification")
        title.setStyleSheet("font-size: 24px; font-weight: bold; margin-bottom: 20px;")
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
        
        container = QWidget()
        container.setLayout(form_layout)
        layout.addWidget(container, alignment=Qt.AlignmentFlag.AlignCenter)
        
        return page

    def create_patient_info_page(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        
        title = QLabel("Step 1: Patient Information")
        title.setStyleSheet("font-size: 20px; font-weight: bold; margin-bottom: 20px;")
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
        self.anatom_site_input.addItems([
            "Unknown site",
            "Head neck",
            "Anterior torso",
            "Lower extremity",
            "Upper extremity",
            "Posterior torso",
            "Palms soles",
            "Oral genital",
            "Lateral torso",
            "Other"
        ])
        
        form_layout.addRow("Patient Name:", self.patient_name_input)
        form_layout.addRow("Birth Date:", self.birth_date_input)
        form_layout.addRow("Sex:", self.sex_input)
        form_layout.addRow("Anatomical Site:", self.anatom_site_input)
        
        btn_next = QPushButton("Next: Upload and Diagnosis")
        btn_next.clicked.connect(self.start_diagnosis)
        form_layout.addRow(btn_next)
        
        form_group.setLayout(form_layout)
        layout.addWidget(form_group, alignment=Qt.AlignmentFlag.AlignCenter)
        
        # Add a logout button at the bottom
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
        self.lbl_doctor.setStyleSheet("font-size: 14px; font-weight: bold;")
        header_layout.addWidget(self.lbl_doctor)
        
        header_layout.addStretch()
        
        btn_next_patient = QPushButton("Finish & Next Patient")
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
        left_layout.addWidget(self.canvas)
        splitter.addWidget(left_panel)
        
        # --- RIGHT PANEL (Controls) ---
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        
        # Upload Section
        upload_group = QGroupBox("Step 2: Analysis")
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
        self.table_pending.setHorizontalHeaderLabels(["Select", "ID", "AI Label", "Conf", "Status"])
        self.table_pending.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table_pending.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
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
        self.btn_approve = QPushButton("✓ Approve")
        self.btn_approve.clicked.connect(self.approve_lesion)
        
        self.btn_fix_box = QPushButton("✗ Fix Box")
        self.btn_fix_box.clicked.connect(self.fix_box_lesion)
        
        self.btn_fix_label = QPushButton("✗ Fix Label")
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
        
        splitter.addWidget(right_panel)
        splitter.setSizes([850, 450])
        
        return page

    def login(self):
        name = self.doctor_name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Login Error", "Please enter your name to start the shift.")
            return
            
        logging.info(f"Doctor logged in: {name}")
        self.current_doctor_name = name
        self.lbl_doctor.setText(f"Logged in as Dr. {name}")
        self.stacked_widget.setCurrentIndex(1) # Go to Patient Info
        
    def start_diagnosis(self):
        # Move from Patient Info to Diagnosis page
        self.stacked_widget.setCurrentIndex(2)

    def logout(self):
        self.current_doctor_name = None
        self.doctor_name_input.clear()
        self.next_patient() # Reset patient data
        self.stacked_widget.setCurrentIndex(0)

    def next_patient(self):
        # Reset Patient Info
        self.patient_name_input.clear()
        self.birth_date_input.setDate(QDate.currentDate())
        self.sex_input.setCurrentIndex(0)
        self.anatom_site_input.setCurrentIndex(0)
        
        # Reset Diagnosis view
        self.canvas.scene.clear()
        self.table_pending.setRowCount(0)
        self.table_saved.setRowCount(0)
        self.current_lesions = []
        self.current_image_path = None
        self.current_record_id = None
        
        self.correct_label_input.setEnabled(False)
        self.btn_save_correction.setEnabled(False)
        
        # Return to Patient Info Page
        self.stacked_widget.setCurrentIndex(1)

    def load_image_and_analyze(self):
        filepath, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg)")
        if not filepath:
            return
            
        # Get inputs from Patient form
        patient_name = self.patient_name_input.text().strip()
        if not patient_name:
            patient_name = "Unknown Patient"
            
        birth_date_str = self.birth_date_input.date().toString("yyyy-MM-dd")
        sex = self.sex_input.currentText()
        site = self.anatom_site_input.currentText()

        self.btn_load.setEnabled(False)
        self.btn_load.setText("Analyzing...")
        
        # Copy image to app/data/images
        filename = os.path.basename(filepath)
        dest_path = os.path.join(os.getcwd(), 'app', 'data', 'images', filename)
        shutil.copy(filepath, dest_path)
        self.current_image_path = dest_path
        
        # Insert Record
        self.current_record_id = database.insert_record(
            self.current_doctor_name, patient_name, birth_date_str, sex, site, dest_path
        )
        
        # Load into Canvas
        self.canvas.load_image(dest_path)
        
        # Clear tables
        self.table_pending.setRowCount(0)
        self.table_saved.setRowCount(0)
        self.current_lesions = []
        
        # Start Worker
        self.worker = InferenceWorker(self.pipeline, dest_path, self.current_record_id)
        self.worker.finished.connect(self.on_analysis_finished)
        self.worker.error.connect(self.on_analysis_error)
        self.worker.start()

    def on_analysis_finished(self, lesions_data, elapsed_time):
        logging.info(f"Analysis finished. Found {len(lesions_data)} lesions in {elapsed_time:.2f}s.")
        self.btn_load.setEnabled(True)
        self.btn_load.setText(f"Upload Image && Analyze (Last: {elapsed_time:.2f}s)")
        self.btn_add_manual.setEnabled(True)
        self.btn_generate_report.setEnabled(True)
        
        for l in lesions_data:
            l['status'] = 'pending'
            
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
        
        from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QWidget
        chk = QCheckBox()
        chk_widget = QWidget()
        chk_layout = QHBoxLayout(chk_widget)
        chk_layout.addWidget(chk)
        chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chk_layout.setContentsMargins(0,0,0,0)
        self.table_pending.setCellWidget(row, 0, chk_widget)
        
        self.table_pending.setItem(row, 1, QTableWidgetItem(str(lesion_id)))
        self.table_pending.setItem(row, 2, QTableWidgetItem(label))
        self.table_pending.setItem(row, 3, QTableWidgetItem(f"{conf:.2f}"))
        self.table_pending.setItem(row, 4, QTableWidgetItem(status_text))

    def update_table_pending(self):
        self.table_pending.setRowCount(0)
        for lesion in self.current_lesions:
            if lesion.get('status', 'pending') == 'pending':
                self._add_pending_row(lesion['id'], lesion['label'], lesion['confidence'], "Pending")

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
                QMessageBox.warning(self, "Selection Error", "Please tick checkboxes or select a pending lesion.")
                return
                
        for lesion_id in lesion_ids:
            lesion = next((l for l in self.current_lesions if l['id'] == lesion_id), None)
            if lesion:
                logging.info(f"Approving lesion ID: {lesion_id}")
                self.save_and_insert_lesion(lesion_id, lesion['box'], lesion['label'])
                self.move_to_saved(lesion_id, lesion['label'], "Approved")
                
        QMessageBox.information(self, "Success", f"Approved {len(lesion_ids)} lesion(s).")
        self.correct_label_input.setEnabled(False)
        self.btn_save_correction.setEnabled(False)

    def fix_box_lesion(self):
        lesion_ids = self.get_checked_pending_lesion_ids()
        lesion_id = None
        if lesion_ids:
            lesion_id = lesion_ids[0]
            if len(lesion_ids) > 1:
                QMessageBox.warning(self, "Multiple Selected", "You can only fix one box at a time. Fixing the first selected one.")
        else:
            selected_rows = self.table_pending.selectedItems()
            if selected_rows:
                row = selected_rows[0].row()
                lesion_id = int(self.table_pending.item(row, 1).text())
            else:
                QMessageBox.warning(self, "Selection Error", "Please select a pending lesion.")
                return
        
        # Enable drawing a new box
        self.canvas.enable_drawing_mode(lesion_id)
        
        QMessageBox.information(self, "Adjust Box", "Please draw a new bounding box on the image by clicking and dragging. The system will automatically re-analyze the new region.")

    def fix_label_lesion(self):
        lesion_ids = self.get_checked_pending_lesion_ids()
        if not lesion_ids:
            selected_rows = self.table_pending.selectedItems()
            if selected_rows:
                row = selected_rows[0].row()
                lesion_ids = [int(self.table_pending.item(row, 1).text())]
            else:
                QMessageBox.warning(self, "Selection Error", "Please tick checkboxes or select a pending lesion.")
                return
        
        # Unlock correction controls
        self.correct_label_input.setEnabled(True)
        self.btn_save_correction.setEnabled(True)
        
        self.fixing_lesion_ids = lesion_ids
        
        first_lesion = next((l for l in self.current_lesions if l['id'] == lesion_ids[0]), None)
        if first_lesion:
            index = self.correct_label_input.findText(first_lesion['label'])
            if index >= 0:
                self.correct_label_input.setCurrentIndex(index)
                
        QMessageBox.information(self, "Adjust Label", f"Fixing label for {len(lesion_ids)} lesion(s). Select correct label and click 'Save Correction'.")

    def on_box_modified(self, lesion_id, rect):
        w = int(rect.width())
        h = int(rect.height())
        x = int(rect.x() + w / 2)
        y = int(rect.y() + h / 2)
        box = [x, y, w, h]
        
        # Auto trigger re-inference
        self.re_worker = ReInferenceWorker(self.pipeline, self.current_image_path, box, lesion_id, self.current_record_id)
        self.re_worker.finished.connect(self.on_reinference_finished)
        self.re_worker.error.connect(self.on_analysis_error)
        self.re_worker.start()
        
    def add_manual_box(self):
        self.canvas.enable_drawing_mode(lesion_id=None)
        QMessageBox.information(self, "Manual Box", "Click and drag on the image to draw a new bounding box. It will be analyzed automatically.")
        
    def on_reinference_finished(self, lesion_id, box, label, conf, crop_path, elapsed_time):
        if lesion_id == -1:
            # New Manual Box
            import time
            new_id = int(time.time() * 1000)
            
            self.current_lesions.append({
                'id': new_id,
                'box': box,
                'label': label,
                'confidence': conf,
                'status': 'pending'
            })
            
            self._add_pending_row(new_id, label, conf, "Manual Box")
            
            self.canvas.draw_boxes(self.current_lesions)
            QMessageBox.information(self, "Re-analysis Complete", f"New manual box prediction: {label} ({elapsed_time:.2f}s).\nYou can now Approve this or Fix the Label.")
            return

        # Update current lesions list
        for lesion in self.current_lesions:
            if lesion['id'] == lesion_id:
                lesion['box'] = box
                lesion['label'] = label
                lesion['confidence'] = conf
                break
                
        # Update UI Table and Combobox
        for row in range(self.table_pending.rowCount()):
            if int(self.table_pending.item(row, 1).text()) == lesion_id:
                self.table_pending.setItem(row, 2, QTableWidgetItem(label))
                self.table_pending.setItem(row, 3, QTableWidgetItem(f"{conf:.2f}"))
                self.table_pending.setItem(row, 4, QTableWidgetItem(f"Adjusted Box ({elapsed_time:.2f}s)"))
                break
                
        index = self.correct_label_input.findText(label)
        if index >= 0:
            self.correct_label_input.setCurrentIndex(index)
            
        self.canvas.draw_boxes(self.current_lesions)
        QMessageBox.information(self, "Re-analysis Complete", f"New prediction: {label} ({elapsed_time:.2f}s).\nYou can now Approve this or Fix the Label.")

    def save_and_insert_lesion(self, lesion_id, final_box, final_label):
        logging.info(f"Saving and inserting lesion {lesion_id} to database...")
        lesion = next((l for l in self.current_lesions if l['id'] == lesion_id), None)
        if not lesion: return
        
        import uuid
        import cv2
        crop_filename = f"crop_{self.current_record_id}_{uuid.uuid4().hex[:8]}.jpg"
        crop_path = os.path.join(os.getcwd(), 'app', 'data', 'crops', crop_filename)
        
        image = cv2.imread(self.current_image_path)
        x_center, y_center, w, h = final_box
        x_min = max(0, int(x_center - w / 2))
        y_min = max(0, int(y_center - h / 2))
        x_max = min(image.shape[1], int(x_center + w / 2))
        y_max = min(image.shape[0], int(y_center + h / 2))
        
        crop = image[y_min:y_max, x_min:x_max]
        cv2.imwrite(crop_path, crop)
        
        database.insert_approved_lesion(
            record_id=self.current_record_id,
            crop_image_path=crop_path,
            ai_box=lesion['box'],
            ai_label=lesion['label'],
            ai_confidence=lesion['confidence'],
            final_box=final_box,
            final_label=final_label
        )

    def save_correction(self):
        if not hasattr(self, 'fixing_lesion_ids') or not self.fixing_lesion_ids:
            return
        
        correct_label = self.correct_label_input.currentText()
        modified_boxes = self.canvas.get_modified_boxes()
        
        for lesion_id in self.fixing_lesion_ids:
            final_box = modified_boxes.get(lesion_id, None)
            if final_box is None:
                lesion = next((l for l in self.current_lesions if l['id'] == lesion_id), None)
                if lesion:
                    final_box = lesion['box']
            
            if final_box:
                self.save_and_insert_lesion(lesion_id, final_box, correct_label)
                self.move_to_saved(lesion_id, correct_label, "Corrected")
        
        QMessageBox.information(self, "Success", f"Correction saved for {len(self.fixing_lesion_ids)} lesion(s).")
        
        self.correct_label_input.setEnabled(False)
        self.btn_save_correction.setEnabled(False)
        self.fixing_lesion_ids = []

    def move_to_saved(self, lesion_id, final_label, status):
        # Update status in current_lesions
        lesion = next((l for l in self.current_lesions if l['id'] == lesion_id), None)
        if lesion:
            lesion['status'] = 'saved'
            
        # Insert into saved table
        row = self.table_saved.rowCount()
        self.table_saved.insertRow(row)
        
        from PyQt6.QtWidgets import QCheckBox
        chk = QCheckBox()
        chk.setChecked(True)
        chk_widget = QWidget()
        chk_layout = QHBoxLayout(chk_widget)
        chk_layout.addWidget(chk)
        chk_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        chk_layout.setContentsMargins(0,0,0,0)
        self.table_saved.setCellWidget(row, 0, chk_widget)
        
        self.table_saved.setItem(row, 1, QTableWidgetItem(str(lesion_id)))
        self.table_saved.setItem(row, 2, QTableWidgetItem(final_label))
        self.table_saved.setItem(row, 3, QTableWidgetItem(status))
        
        # Remove from pending table
        for r in range(self.table_pending.rowCount() - 1, -1, -1):
            if int(self.table_pending.item(r, 1).text()) == lesion_id:
                self.table_pending.removeRow(r)
                break
                
        # Redraw canvas to update colors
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
                    
                    lesion = next((l for l in self.current_lesions if l['id'] == l_id), None)
                    if lesion:
                        selected_lesions.append({
                            'id': l_id,
                            'box': lesion['box'],
                            'label': final_label
                        })
        
        if not selected_lesions:
            QMessageBox.warning(self, "Export Error", "Please select at least one lesion to include in the report.")
            return
            
        save_path, _ = QFileDialog.getSaveFileName(self, "Save PDF Report", "Lesion_Report.pdf", "PDF Files (*.pdf)")
        if not save_path: return
        
        patient_name = self.patient_name_input.text().strip() or "Unknown Patient"
        birth_date_str = self.birth_date_input.date().toString("yyyy-MM-dd")
        sex = self.sex_input.currentText()
        site = self.anatom_site_input.currentText()
        
        from app.report_generator import generate_pdf_report
        try:
            generate_pdf_report(
                save_path,
                self.current_doctor_name,
                patient_name,
                birth_date_str,
                sex,
                site,
                self.current_image_path,
                selected_lesions
            )
            logging.info(f"PDF successfully generated at: {save_path}")
            QMessageBox.information(self, "Success", f"Report saved successfully at:\n{save_path}")
        except Exception as e:
            logging.error(f"Failed to generate report: {str(e)}", exc_info=True)
            QMessageBox.critical(self, "Export Error", f"An error occurred while generating the report: {str(e)}")
