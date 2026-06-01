import os
import cv2
from fpdf import FPDF

# Lesion description dictionary
LESION_INFO = {
    'MEL': {'name': 'Melanoma', 'desc': 'A dangerous type of skin cancer arising from melanocytes.'},
    'NV': {'name': 'Melanocytic Nevus', 'desc': 'Common mole (benign).'},
    'BCC': {'name': 'Basal Cell Carcinoma', 'desc': 'Most common type of skin cancer, usually slow-growing.'},
    'AK': {'name': 'Actinic Keratosis', 'desc': 'Precancerous lesion caused by sun exposure.'},
    'BKL': {'name': 'Benign Keratosis-like Lesion', 'desc': 'Includes seborrheic keratosis, solar lentigo, etc.'},
    'DF': {'name': 'Dermatofibroma', 'desc': 'Benign fibrous skin lesion.'},
    'VASC': {'name': 'Vascular Lesion', 'desc': 'Includes angiomas, hemangiomas, etc.'},
    'SCC': {'name': 'Squamous Cell Carcinoma', 'desc': 'A common type of skin cancer, can be invasive.'},
    'UNK': {'name': 'Unknown / Out-of-Distribution', 'desc': 'Lesions not belonging to known classes (OOD).'}
}

def generate_pdf_report(save_path, doctor_name, patient_name, birth_date, sex, anatom_site, raw_image_path, selected_lesions):
    """
    selected_lesions: list of dicts: {'id': int, 'box': [x,y,w,h], 'label': str}
    """
    # 1. Annotate the image
    img = cv2.imread(raw_image_path)
    
    annotated_img_path = os.path.join(os.path.dirname(raw_image_path), "annotated_temp.jpg")
    
    for idx, lesion in enumerate(selected_lesions):
        x, y, w, h = lesion['box']
        x_min = int(x - w / 2)
        y_min = int(y - h / 2)
        x_max = int(x + w / 2)
        y_max = int(y + h / 2)
        
        # Draw green rectangle
        cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        # Draw number
        number_text = str(idx + 1)
        # Background for text
        (text_w, text_h), _ = cv2.getTextSize(number_text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
        cv2.rectangle(img, (x_min, y_min - text_h - 10), (x_min + text_w + 10, y_min), (0, 255, 0), -1)
        cv2.putText(img, number_text, (x_min + 5, y_min - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)

    cv2.imwrite(annotated_img_path, img)
    
    # 2. Create PDF
    pdf = FPDF()
    pdf.add_page()
    
    # Title
    pdf.set_font("Arial", 'B', 16)
    pdf.cell(0, 10, "Medical Image Lesion Analysis Report", ln=True, align='C')
    pdf.ln(10)
    
    # Patient Info
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Patient Information", ln=True)
    pdf.set_font("Arial", '', 11)
    pdf.cell(50, 8, f"Patient Name: {patient_name}")
    pdf.cell(50, 8, f"Birth Date: {birth_date}", ln=True)
    pdf.cell(50, 8, f"Sex: {sex}")
    pdf.cell(50, 8, f"Anatomical Site: {anatom_site}", ln=True)
    pdf.cell(0, 8, f"Evaluating Doctor: Dr. {doctor_name}", ln=True)
    pdf.ln(5)
    
    # Image
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Visual Evidence (Annotated Image)", ln=True)
    
    # Fit image to width 150 (centered)
    pdf.image(annotated_img_path, x=30, w=150)
    pdf.ln(10)
    
    # Findings Table
    pdf.set_font("Arial", 'B', 12)
    pdf.cell(0, 8, "Diagnosis Details", ln=True)
    pdf.ln(2)
    
    pdf.set_font("Arial", '', 11)
    for idx, lesion in enumerate(selected_lesions):
        lbl = lesion['label']
        info = LESION_INFO.get(lbl, LESION_INFO['UNK'])
        name = info['name']
        desc = info['desc']
        
        text = f"{idx + 1} - {name} - {desc}"
        pdf.multi_cell(0, 8, text)
        pdf.ln(2)
        
    pdf.output(save_path)
    
    # Cleanup temp image
    if os.path.exists(annotated_img_path):
        os.remove(annotated_img_path)
