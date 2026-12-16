from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, Signal, QPointF, QRectF
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QBrush
from PySide6.QtWidgets import (QWidget, QHBoxLayout, QLabel, QSlider, QDoubleSpinBox,
                               QGraphicsView, QGraphicsScene, QGraphicsPixmapItem,
                               QPushButton, QColorDialog, QGraphicsRectItem, QGraphicsEllipseItem)


def np_to_qimage(arr: np.ndarray) -> QImage:
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        return QImage(arr.data, w, h, w, QImage.Format_Grayscale8).copy()
    if arr.shape[2] == 3:
        return QImage(arr.data, w, h, 3 * w, QImage.Format_RGB888).copy()
    return QImage(arr.data, w, h, 4 * w, QImage.Format_RGBA8888).copy()


def checkerboard(w, h, s=16):
    yy, xx = np.mgrid[0:h, 0:w]
    c = (((yy // s) + (xx // s)) % 2).astype(np.uint8)
    img = np.where(c[..., None] > 0, 205, 245).astype(np.uint8)
    return np.repeat(img, 3, 2)


class LabeledSlider(QWidget):
    valueChanged = Signal(float)

    def __init__(self, label, lo, hi, value, step=0.01, decimals=2, suffix="", tip=""):
        super().__init__()
        self.lo, self.hi, self.step = lo, hi, step
        self.default = value
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(label)
        self.label.setMinimumWidth(130)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setRange(0, int(round((hi - lo) / step)))
        self.spin = QDoubleSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setDecimals(decimals)
        self.spin.setSingleStep(step)
        self.spin.setSuffix(suffix)
        self.spin.setFixedWidth(82)
        lay.addWidget(self.label)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        if tip:
            self.setToolTip(tip)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)
        self.setValue(value)

    def _from_slider(self, i):
        v = self.lo + i * self.step
        if abs(self.spin.value() - v) > self.step / 2:
            self.spin.blockSignals(True); self.spin.setValue(v); self.spin.blockSignals(False)
            self.valueChanged.emit(self.value())

    def _from_spin(self, v):
        self.slider.blockSignals(True)
        self.slider.setValue(int(round((v - self.lo) / self.step)))
        self.slider.blockSignals(False)
        self.valueChanged.emit(self.value())

    def value(self) -> float:
        return float(self.spin.value())

    def setValue(self, v):
        self.spin.setValue(v)

    def reset(self):
        self.setValue(self.default)


class ColorButton(QPushButton):
    colorChanged = Signal(tuple)

    def __init__(self, color=(255, 255, 255)):
        super().__init__()
        self.setFixedWidth(60)
        self._c = tuple(color)
        self._refresh()
        self.clicked.connect(self._pick)

    def _refresh(self):
        r, g, b = self._c
        self.setStyleSheet(f"background-color: rgb({r},{g},{b}); border: 1px solid #555; min-height: 20px;")

    def _pick(self):
        c = QColorDialog.getColor(QColor(*self._c), self, "Choose colour")
        if c.isValid():
            self.setColor((c.red(), c.green(), c.blue()))
            self.colorChanged.emit(self._c)

    def color(self):
        return self._c

    def setColor(self, c):
        self._c = tuple(int(v) for v in c)
        self._refresh()


class ImageCanvas(QGraphicsView):
    """Zoomable image view. Optional brush / box tools in image coordinates."""
    strokeAt = Signal(float, float, bool)   # x, y, is_first_point
    strokeEnd = Signal()
    boxDrawn = Signal(QRectF)
    clickedAt = Signal(float, float)

    def __init__(self, checker=False):
        super().__init__()
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.SmoothPixmapTransform | QPainter.Antialiasing)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.ScrollHandDrag)
        self.setBackgroundBrush(QBrush(QColor(60, 60, 66)))
        self._pix = QGraphicsPixmapItem()
        self._pix.setTransformationMode(Qt.SmoothTransformation)
        self._overlay = QGraphicsPixmapItem()
        self._overlay.setOpacity(0.55)
        self.scene().addItem(self._pix)
        self.scene().addItem(self._overlay)
        self._checker = checker
        self._tool = "pan"
        self._drag = False
        self._box_start = None
        self._box_item = None
        self.brush_radius = 12
        self._cursor = QGraphicsEllipseItem()
        self._cursor.setPen(QPen(QColor(255, 255, 255), 0))
        self._cursor.setVisible(False)
        self.scene().addItem(self._cursor)
        self._size = None
        self.setMouseTracking(True)
        self.placeholder = ""

    def set_tool(self, tool):
        self._tool = tool
        self.setDragMode(QGraphicsView.ScrollHandDrag if tool == "pan" else QGraphicsView.NoDrag)
        self._cursor.setVisible(tool in ("add", "erase"))

    def set_image(self, arr: np.ndarray | None, fit=None):
        if arr is None:
            self._pix.setPixmap(QPixmap()); self._overlay.setPixmap(QPixmap())
            self._size = None
            self.viewport().update()
            return
        h, w = arr.shape[:2]
        if self._checker and arr.ndim == 3 and arr.shape[2] == 4:
            cb = checkerboard(w, h, max(8, w // 64)).astype(np.float32)
            a = arr[..., 3:4].astype(np.float32) / 255.0
            arr = (arr[..., :3] * a + cb * (1 - a)).astype(np.uint8)
        new = self._size != (w, h)
        self._pix.setPixmap(QPixmap.fromImage(np_to_qimage(arr)))
        self.scene().setSceneRect(QRectF(0, 0, w, h))
        self._size = (w, h)
        if fit or (fit is None and new):
            self.fit()

    def set_overlay(self, rgba: np.ndarray | None, opacity=0.55):
        if rgba is None:
            self._overlay.setPixmap(QPixmap())
        else:
            self._overlay.setPixmap(QPixmap.fromImage(np_to_qimage(rgba)))
            self._overlay.setOpacity(opacity)

    def fit(self):
        if self._size:
            self.fitInView(QRectF(0, 0, *self._size), Qt.KeepAspectRatio)

    def wheelEvent(self, e):
        f = 1.2 if e.angleDelta().y() > 0 else 1 / 1.2
        self.scale(f, f)

    def mouseDoubleClickEvent(self, e):
        self.fit()

    def _img_pos(self, e) -> QPointF:
        return self.mapToScene(e.position().toPoint())

    def mousePressEvent(self, e):
        if self._size and e.button() == Qt.LeftButton and self._tool in ("add", "erase"):
            p = self._img_pos(e)
            self._drag = True
            self.strokeAt.emit(p.x(), p.y(), True)
            return
        if self._size and e.button() == Qt.LeftButton and self._tool == "box":
            self._box_start = self._img_pos(e)
            self._box_item = QGraphicsRectItem()
            self._box_item.setPen(QPen(QColor(255, 220, 0), 0, Qt.DashLine))
            self.scene().addItem(self._box_item)
            return
        if self._size and e.button() == Qt.LeftButton and self._tool == "pick":
            p = self._img_pos(e)
            self.clickedAt.emit(p.x(), p.y())
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        p = self._img_pos(e)
        if self._tool in ("add", "erase"):
            r = self.brush_radius
            self._cursor.setRect(p.x() - r, p.y() - r, 2 * r, 2 * r)
            if self._drag:
                self.strokeAt.emit(p.x(), p.y(), False)
            return
        if self._tool == "box" and self._box_start is not None:
            self._box_item.setRect(QRectF(self._box_start, p).normalized())
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if self._drag:
            self._drag = False
            self.strokeEnd.emit()
            return
        if self._box_start is not None:
            r = self._box_item.rect()
            self.scene().removeItem(self._box_item)
            self._box_item = None
            self._box_start = None
            if r.width() > 4 and r.height() > 4:
                self.boxDrawn.emit(r)
            return
        super().mouseReleaseEvent(e)

    def drawForeground(self, painter, rect):
        if not self._size and self.placeholder:
            painter.save()
            painter.resetTransform()
            painter.setPen(QColor(200, 200, 205))
            painter.drawText(self.viewport().rect(), Qt.AlignCenter | Qt.TextWordWrap, self.placeholder)
            painter.restore()
