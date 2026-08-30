def xywh_to_xyxy(box):
    """Convert [x_center, y_center, width, height] to [x_min, y_min, x_max, y_max]."""
    x, y, w, h = box
    return [int(x - w / 2), int(y - h / 2), int(x + w / 2), int(y + h / 2)]


def xyxy_to_xywh(x1, y1, x2, y2):
    """Convert [x_min, y_min, x_max, y_max] to [x_center, y_center, width, height]."""
    w = x2 - x1
    h = y2 - y1
    x = x1 + w / 2
    y = y1 + h / 2
    return [int(x), int(y), int(w), int(h)]


def clamp_box_to_image(box, image_width, image_height):
    """Clamp a [x_min, y_min, x_max, y_max] box to image dimensions."""
    x1, y1, x2, y2 = box
    x1 = max(0, min(x1, image_width - 1))
    y1 = max(0, min(y1, image_height - 1))
    x2 = max(0, min(x2, image_width - 1))
    y2 = max(0, min(y2, image_height - 1))
    return [x1, y1, x2, y2]


def format_boolean_presence(value):
    return "Yes" if value else "No"


def format_choice_value(value):
    if not value:
        return ""
    return value.replace("_", " ").title()


def format_measurement(value, unit="mm"):
    if value is None:
        return ""
    return f"{value} {unit}"


def format_annotation_value(ann):
    """Format the value string based on geometry_type."""
    g_type = ann.get("geometry_type", "NONE")
    if g_type == "BOOLEAN":
        return format_boolean_presence(ann.get("presence"))
    elif g_type == "CHOICE":
        return format_choice_value(ann.get("selected_value"))
    elif g_type == "LINE":
        return format_measurement(ann.get("measurement_value"), ann.get("measurement_unit", "mm"))
    elif g_type == "BOX" and ann.get("x_center") is not None:
        return f"x={int(ann['x_center'])}, y={int(ann['y_center'])}, w={int(ann['width'])}, h={int(ann['height'])}"
    return ""


def group_annotations_by_group(annotations):
    """Group annotations by their feature group name."""
    grouped = {}
    for ann in annotations:
        grp = ann.get("group_name", "Unknown")
        if grp not in grouped:
            grouped[grp] = []
        grouped[grp].append(ann)
    return grouped
