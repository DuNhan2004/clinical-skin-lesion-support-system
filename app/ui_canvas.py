from PyQt6.QtCore import QLineF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPen, QPixmap
from PyQt6.QtWidgets import (
    QGraphicsLineItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsTextItem,
    QGraphicsView,
)

from .constants import FEATURE_GROUP_COLORS


class BoundingBoxItem(QGraphicsRectItem):
    def __init__(
        self,
        rect,
        lesion_id=None,
        label="",
        status="pending",
        box_type="LESION",
        feature_id=None,
        annotation_id=None,
        *args,
        **kwargs,
    ):
        super().__init__(rect, *args, **kwargs)
        self.lesion_id = lesion_id
        self.label = label
        self.status = status
        self.box_type = box_type
        self.feature_id = feature_id
        self.annotation_id = annotation_id

        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)

        self._update_pen()

    def _update_pen(self):
        if self.box_type == "LESION":
            color = QColor(0, 255, 0, 200) if self.status == "saved" else QColor(255, 0, 0, 200)
            width = 2
        else:  # FEATURE
            # We rely on parent for specific colors or fallback to cyan
            color = QColor(0, 200, 220, 220)
            width = 2

        pen = QPen(color)
        pen.setWidth(width)
        self.setPen(pen)

    def itemChange(self, change, value):
        return super().itemChange(change, value)


class MeasurementLineItem(QGraphicsLineItem):
    def __init__(
        self, line, lesion_id=None, label="", feature_id=None, annotation_id=None, *args, **kwargs
    ):
        super().__init__(line, *args, **kwargs)
        self.lesion_id = lesion_id
        self.label = label
        self.box_type = "LINE"
        self.feature_id = feature_id
        self.annotation_id = annotation_id

        pen = QPen(QColor(255, 255, 0, 255))
        pen.setWidth(2)
        self.setPen(pen)


class ImageGraphicsView(QGraphicsView):
    box_selected = pyqtSignal(object)
    box_modified = pyqtSignal(object, QRectF)
    feature_box_drawn = pyqtSignal(object, int, list)
    feature_line_drawn = pyqtSignal(
        object, int, list
    )  # lesion_id, feature_id, [x1, y1, x2, y2] # lesion_id, feature_id, box_xywh

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.pixmap_item = None

        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(self.renderHints())

        self.is_drawing = False
        self.drawing_type = None  # 'LESION' or 'FEATURE'
        self.start_point = None
        self.current_drawing_box = None
        self.editing_lesion_id = None
        self.editing_feature_id = None

    def get_group_qcolor(self, group_name):
        c_dict = FEATURE_GROUP_COLORS.get(group_name, FEATURE_GROUP_COLORS["DEFAULT"])
        r, g, b = c_dict["rgb"]
        return QColor(r, g, b, 220)

    def create_feature_label(self, text, position, color):
        text_item = QGraphicsTextItem(text)
        text_item.setDefaultTextColor(color)
        text_item.setPos(position)
        text_item.is_feature_label = True
        return text_item

    def load_image(self, filepath):
        self.scene.clear()
        pixmap = QPixmap(filepath)
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.setSceneRect(self.pixmap_item.boundingRect())
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def clear_lesion_boxes(self):
        for item in self.scene.items():
            if isinstance(item, BoundingBoxItem) and item.box_type == "LESION":
                self.scene.removeItem(item)

    def clear_feature_boxes(self):
        # We collect items to remove first to avoid modifying list during iteration
        items_to_remove = []
        for item in self.scene.items():
            if isinstance(item, BoundingBoxItem) and item.box_type == "FEATURE":
                items_to_remove.append(item)
            elif isinstance(item, QGraphicsTextItem) and hasattr(item, "is_feature_label"):
                items_to_remove.append(item)
            elif isinstance(item, MeasurementLineItem):
                items_to_remove.append(item)
        for item in items_to_remove:
            self.scene.removeItem(item)

    def draw_boxes(self, lesions_data):
        self.clear_lesion_boxes()
        for lesion in lesions_data:
            x, y, w, h = lesion["box"]
            x_min = x - w / 2
            y_min = y - h / 2
            status = lesion.get("status", "pending")
            rect = QRectF(x_min, y_min, w, h)
            box_item = BoundingBoxItem(
                rect,
                lesion_id=lesion["id"],
                label=lesion["label"],
                status=status,
                box_type="LESION",
            )
            self.scene.addItem(box_item)

    def draw_feature_annotations(self, annotations_data):
        self.clear_feature_boxes()
        for ann in annotations_data:
            grp = ann.get("group_name", "")
            c = self.get_group_qcolor(grp)

            if ann.get("geometry_type") == "BOX" and ann.get("x_center") is not None:
                x = ann["x_center"]
                y = ann["y_center"]
                w = ann["width"]
                h = ann["height"]
                rect = QRectF(x - w / 2, y - h / 2, w, h)
                box_item = BoundingBoxItem(
                    rect,
                    lesion_id=ann["lesion_id"],
                    label=ann["name_en"],
                    box_type="FEATURE",
                    feature_id=ann["feature_id"],
                    annotation_id=ann["annotation_id"],
                )
                pen = QPen(c)
                pen.setWidth(2)
                box_item.setPen(pen)
                self.scene.addItem(box_item)

                text_item = self.create_feature_label(ann["name_en"], rect.topLeft(), c)
                self.scene.addItem(text_item)

            elif ann.get("geometry_type") == "LINE" and ann.get("x1") is not None:
                line = QLineF(ann["x1"], ann["y1"], ann["x2"], ann["y2"])
                line_item = MeasurementLineItem(
                    line,
                    lesion_id=ann["lesion_id"],
                    feature_id=ann["feature_id"],
                    annotation_id=ann["annotation_id"],
                )
                self.scene.addItem(line_item)

                val = ann.get("measurement_value", 0)
                unit = ann.get("measurement_unit", "mm")
                text_item = self.create_feature_label(
                    f"{val} {unit}", line.p1(), QColor(255, 255, 0)
                )
                self.scene.addItem(text_item)

    def highlight_box(self, lesion_id):
        for item in self.scene.items():
            if isinstance(item, BoundingBoxItem) and item.box_type == "LESION":
                if item.lesion_id == lesion_id:
                    item.setSelected(True)
                    pen = item.pen()
                    pen.setColor(QColor(255, 255, 0, 255))
                    pen.setWidth(4)
                    item.setPen(pen)
                else:
                    item.setSelected(False)
                    item._update_pen()

    def get_modified_boxes(self):
        modified_boxes = {}
        for item in self.scene.items():
            if isinstance(item, BoundingBoxItem) and item.box_type == "LESION":
                rect = item.sceneBoundingRect()
                w = rect.width()
                h = rect.height()
                x = rect.x() + w / 2
                y = rect.y() + h / 2
                modified_boxes[item.lesion_id] = [int(x), int(y), int(w), int(h)]
        return modified_boxes

    def enable_lesion_box_mode(self, lesion_id=None):
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.editing_lesion_id = lesion_id
        self.drawing_type = "LESION"

        if lesion_id is not None:
            for item in self.scene.items():
                if (
                    isinstance(item, BoundingBoxItem)
                    and item.box_type == "LESION"
                    and item.lesion_id == lesion_id
                ):
                    self.scene.removeItem(item)
                    break

    def enable_feature_box_mode(self, lesion_id, feature_id, feature_name):
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.editing_lesion_id = lesion_id
        self.editing_feature_id = feature_id
        self.drawing_type = "FEATURE"

    def enable_feature_line_mode(self, lesion_id, feature_id, feature_name):
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.editing_lesion_id = lesion_id
        self.editing_feature_id = feature_id
        self.drawing_type = "LINE"

    def disable_drawing_mode(self):
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.editing_lesion_id = None
        self.editing_feature_id = None
        self.drawing_type = None
        self.is_drawing = False

    def mousePressEvent(self, event):
        if self.drawing_type and event.button() == Qt.MouseButton.LeftButton:
            self.is_drawing = True
            self.start_point = self.mapToScene(event.pos())
            if self.drawing_type == "LINE":
                line = QLineF(self.start_point, self.start_point)
                self.current_drawing_box = MeasurementLineItem(
                    line, lesion_id=self.editing_lesion_id, feature_id=self.editing_feature_id
                )
            else:
                rect = QRectF(self.start_point, self.start_point)
                self.current_drawing_box = BoundingBoxItem(
                    rect,
                    lesion_id=self.editing_lesion_id,
                    box_type=self.drawing_type,
                    feature_id=self.editing_feature_id,
                )
            self.scene.addItem(self.current_drawing_box)
        else:
            super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self.is_drawing and self.current_drawing_box:
            end_point = self.mapToScene(event.pos())
            if self.drawing_type == "LINE":
                line = QLineF(self.start_point, end_point)
                self.current_drawing_box.setLine(line)
            else:
                rect = QRectF(self.start_point, end_point).normalized()
                self.current_drawing_box.setRect(rect)
        else:
            super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self.is_drawing and event.button() == Qt.MouseButton.LeftButton:
            self.is_drawing = False
            if self.current_drawing_box:
                if self.drawing_type in ["LESION", "FEATURE"]:
                    rect = self.current_drawing_box.rect()
                    w = rect.width()
                    h = rect.height()
                    x = rect.x() + w / 2
                    y = rect.y() + h / 2
                    box = [int(x), int(y), int(w), int(h)]

                    if self.drawing_type == "LESION":
                        emit_id = (
                            self.editing_lesion_id if self.editing_lesion_id is not None else -1
                        )
                        self.box_modified.emit(emit_id, QRectF(rect))
                    elif self.drawing_type == "FEATURE":
                        self.feature_box_drawn.emit(
                            self.editing_lesion_id, self.editing_feature_id, box
                        )
                    self.scene.removeItem(self.current_drawing_box)
                elif self.drawing_type == "LINE":
                    line = self.current_drawing_box.line()
                    coords = [line.x1(), line.y1(), line.x2(), line.y2()]
                    self.feature_line_drawn.emit(
                        self.editing_lesion_id, self.editing_feature_id, coords
                    )
                    self.scene.removeItem(self.current_drawing_box)

            self.current_drawing_box = None
            self.disable_drawing_mode()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        zoom_in_factor = 1.15
        zoom_out_factor = 1 / zoom_in_factor
        if event.angleDelta().y() > 0:
            zoom_factor = zoom_in_factor
        else:
            zoom_factor = zoom_out_factor
        self.scale(zoom_factor, zoom_factor)
