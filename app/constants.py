CLASS_NAMES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]

LESION_INFO = {
    "MEL": {
        "name": "Melanoma",
        "desc": "A dangerous type of skin cancer arising from melanocytes.",
    },
    "NV": {"name": "Melanocytic Nevus", "desc": "Common mole (benign)."},
    "BCC": {
        "name": "Basal Cell Carcinoma",
        "desc": "Most common type of skin cancer, usually slow-growing.",
    },
    "AK": {"name": "Actinic Keratosis", "desc": "Precancerous lesion caused by sun exposure."},
    "BKL": {
        "name": "Benign Keratosis-like Lesion",
        "desc": "Includes seborrheic keratosis, solar lentigo, etc.",
    },
    "DF": {"name": "Dermatofibroma", "desc": "Benign fibrous skin lesion."},
    "VASC": {"name": "Vascular Lesion", "desc": "Includes angiomas, hemangiomas, etc."},
    "SCC": {
        "name": "Squamous Cell Carcinoma",
        "desc": "A common type of skin cancer, can be invasive.",
    },
    "UNK": {
        "name": "Unknown / Out-of-Distribution",
        "desc": "Lesions not belonging to known classes (OOD).",
    },
}

# Colors: BGR for OpenCV, RGB for PyQt
FEATURE_GROUP_COLORS = {
    "Pigment": {"bgr": (255, 255, 0), "rgb": (0, 255, 255)},  # Cyan
    "Vascular": {"bgr": (147, 20, 255), "rgb": (255, 20, 147)},  # Pink/Red
    "Keratin/Surface": {"bgr": (0, 165, 255), "rgb": (255, 165, 0)},  # Orange
    "Regression/White Structures": {"bgr": (255, 0, 255), "rgb": (255, 0, 255)},  # Purple
    "DEFAULT": {"bgr": (255, 191, 0), "rgb": (0, 191, 255)},  # Default Cyan-ish
}

DIAMETER_FEATURE_CODE = "diameter_area"
DIAMETER_DISPLAY_NAME = "Diameter Measurement"

ACTIVE_REGION_GROUPS = ["Pigment", "Vascular", "Keratin/Surface", "Regression/White Structures"]
DEPRECATED_GROUPS = ["Color"]
DEPRECATED_FEATURE_CODES = ["lesion_to_skin_contrast"]
