import sys
from PyQt6.QtWidgets import QGraphicsView, QGraphicsScene, QGraphicsRectItem
from PyQt6.QtCore import Qt, QRectF, pyqtSignal, pyqtSlot
from PyQt6.QtGui import QPen, QColor, QPixmap, QImage

class BoundingBoxItem(QGraphicsRectItem):
    def __init__(self, rect, lesion_id=None, label="", status="pending", *args, **kwargs):
        super().__init__(rect, *args, **kwargs)
        self.lesion_id = lesion_id
        self.label = label
        self.status = status
        
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemIsSelectable, True)
        self.setFlag(QGraphicsRectItem.GraphicsItemFlag.ItemSendsGeometryChanges, True)
        
        color = QColor(0, 255, 0, 200) if status == "saved" else QColor(255, 0, 0, 200)
        pen = QPen(color)
        pen.setWidth(2)
        self.setPen(pen)
        
        # Add a text label item as child
        # from PyQt6.QtWidgets import QGraphicsTextItem
        # self.text_item = QGraphicsTextItem(label, self)
        # self.text_item.setDefaultTextColor(QColor("black"))
        # self.text_item.setPos(rect.topLeft())

    def itemChange(self, change, value):
        # We can emit signals here if needed when box is moved
        return super().itemChange(change, value)

class ImageGraphicsView(QGraphicsView):
    box_selected = pyqtSignal(int)
    box_modified = pyqtSignal(int, QRectF)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.scene = QGraphicsScene(self)
        self.setScene(self.scene)
        self.pixmap_item = None
        
        # Interactive modes
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setRenderHint(self.renderHints()) # Antialiasing
        
        # Drawing mode
        self.is_drawing = False
        self.is_drawing_mode = False
        self.start_point = None
        self.current_drawing_box = None
        self.editing_lesion_id = None
        
    def load_image(self, filepath):
        self.scene.clear()
        pixmap = QPixmap(filepath)
        self.pixmap_item = self.scene.addPixmap(pixmap)
        self.setSceneRect(self.pixmap_item.boundingRect())
        self.fitInView(self.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def draw_boxes(self, lesions_data):
        """lesions_data: list of dicts with 'id', 'box'=[x,y,w,h], 'label', 'status'"""
        # Clear existing boxes
        for item in self.scene.items():
            if isinstance(item, BoundingBoxItem):
                self.scene.removeItem(item)

        for lesion in lesions_data:
            x, y, w, h = lesion['box']
            # Convert x_center, y_center to x_min, y_min
            # YOLO usually outputs x_center, y_center, w, h
            x_min = x - w / 2
            y_min = y - h / 2
            
            status = lesion.get('status', 'pending')
            rect = QRectF(x_min, y_min, w, h)
            box_item = BoundingBoxItem(rect, lesion_id=lesion['id'], label=lesion['label'], status=status)
            self.scene.addItem(box_item)
            
    def highlight_box(self, lesion_id):
        for item in self.scene.items():
            if isinstance(item, BoundingBoxItem):
                if item.lesion_id == lesion_id:
                    item.setSelected(True)
                    # Highlight selected with Yellow and thicker line
                    pen = item.pen()
                    pen.setColor(QColor(255, 255, 0, 255))
                    pen.setWidth(4)
                    item.setPen(pen)
                else:
                    item.setSelected(False)
                    pen = item.pen()
                    color = QColor(0, 255, 0, 200) if item.status == "saved" else QColor(255, 0, 0, 200)
                    pen.setColor(color)
                    pen.setWidth(2)
                    item.setPen(pen)

    def get_modified_boxes(self):
        modified_boxes = {}
        for item in self.scene.items():
            if isinstance(item, BoundingBoxItem):
                rect = item.sceneBoundingRect()
                # Convert back to x_center, y_center, w, h
                w = rect.width()
                h = rect.height()
                x = rect.x() + w / 2
                y = rect.y() + h / 2
                modified_boxes[item.lesion_id] = [int(x), int(y), int(w), int(h)]
        return modified_boxes
        
    def enable_drawing_mode(self, lesion_id=None):
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.editing_lesion_id = lesion_id
        self.is_drawing_mode = True
        
        if lesion_id is not None:
            # Remove old box for this lesion
            for item in self.scene.items():
                if isinstance(item, BoundingBoxItem) and item.lesion_id == lesion_id:
                    self.scene.removeItem(item)
                    break
                
    def disable_drawing_mode(self):
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.editing_lesion_id = None
        self.is_drawing_mode = False
        
    def mousePressEvent(self, event):
        if self.is_drawing_mode and event.button() == Qt.MouseButton.LeftButton:
            self.is_drawing = True
            self.start_point = self.mapToScene(event.pos())
            rect = QRectF(self.start_point, self.start_point)
            self.current_drawing_box = BoundingBoxItem(rect, lesion_id=self.editing_lesion_id)
            self.scene.addItem(self.current_drawing_box)
        else:
            super().mousePressEvent(event)
            
    def mouseMoveEvent(self, event):
        if self.is_drawing and self.current_drawing_box:
            end_point = self.mapToScene(event.pos())
            rect = QRectF(self.start_point, end_point).normalized()
            self.current_drawing_box.setRect(rect)
        else:
            super().mouseMoveEvent(event)
            
    def mouseReleaseEvent(self, event):
        if self.is_drawing and event.button() == Qt.MouseButton.LeftButton:
            self.is_drawing = False
            if self.current_drawing_box:
                rect = self.current_drawing_box.rect()
                w = rect.width()
                h = rect.height()
                x = rect.x() + w / 2
                y = rect.y() + h / 2
                box = [int(x), int(y), int(w), int(h)]
                emit_id = self.editing_lesion_id if self.editing_lesion_id is not None else -1
                self.box_modified.emit(emit_id, QRectF(rect))
            self.current_drawing_box = None
            self.disable_drawing_mode()
        else:
            super().mouseReleaseEvent(event)

    def wheelEvent(self, event):
        # Zoom in/out
        zoom_in_factor = 1.15
        zoom_out_factor = 1 / zoom_in_factor
        if event.angleDelta().y() > 0:
            zoom_factor = zoom_in_factor
        else:
            zoom_factor = zoom_out_factor
        self.scale(zoom_factor, zoom_factor)
