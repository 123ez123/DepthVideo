from __future__ import annotations
import os
import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import Qt, QThread, Signal, QSettings, QUrl
from PySide6.QtGui import QImage, QPixmap, QDesktopServices, QColor
from PySide6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFileDialog, QTableWidget, QTableWidgetItem, QHeaderView,
    QComboBox, QCheckBox, QLineEdit, QProgressBar, QPlainTextEdit, QSplitter,
    QMessageBox, QAbstractItemView, QGroupBox, QFormLayout, QScrollArea)
from engine import DepthEngine, Options, Cancelled, VIDEO_EXTENSIONS, IMAGE_EXTENSIONS, MEDIA_EXTENSIONS

def image_from_array(array, gray=False):
    import cv2
    if gray:
        rgb = cv2.cvtColor(array, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()

class Worker(QThread):
    status = Signal(str)
    row = Signal(int, str, str)
    progress = Signal(int, int, int, float)
    preview = Signal(QImage, QImage)

    def __init__(self, jobs, options):
        super().__init__()
        self.jobs, self.options = jobs, options
        self.cancel_event = threading.Event()

    def run(self):
        engine = DepthEngine(self.options, self.cancel_event, self.status.emit)
        try:
            engine.load()
        except Cancelled:
            self.status.emit('已取消。')
            return
        except Exception as exc:
            self.status.emit(f'初始化失败：{exc}')
            for index, _ in self.jobs:
                self.row.emit(index, '失败', str(exc))
            return
        for index, source in self.jobs:
            if self.cancel_event.is_set():
                break
            self.row.emit(index, '处理中', '')
            try:
                target = engine.convert(source,
                    lambda done, total, speed, i=index: self.progress.emit(i, done, total, speed),
                    lambda a, b: self.preview.emit(image_from_array(a), image_from_array(b, True)))
                self.row.emit(index, '已完成', str(target))
            except Cancelled:
                self.row.emit(index, '已取消', '')
                break
            except Exception as exc:
                self.row.emit(index, '失败', str(exc))
                self.status.emit(f'{Path(source).name}：{exc}')
        self.status.emit('队列已停止。' if self.cancel_event.is_set() else '队列处理结束。')

class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('DepthVideo 1.1 · 图片 / 视频转深度')
        self.resize(1180, 850)
        self.setAcceptDrops(True)
        self.settings = QSettings('DepthVideo', 'DepthVideo')
        self.worker = None
        self.paths = []
        self.results = {}
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(28, 24, 28, 20)
        layout.setSpacing(14)
        title = QLabel('DepthVideo  /  图片 · 视频转深度')
        title.setObjectName('title')
        layout.addWidget(title)
        sub = QLabel('本地 AI 深度估计 · 批量处理 · 自动选择 GPU / CPU')
        sub.setObjectName('subtitle')
        layout.addWidget(sub)
        body = QSplitter(Qt.Orientation.Horizontal)
        layout.addWidget(body, 1)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 12, 0)
        toolbar = QHBoxLayout()
        self.add_button = QPushButton('＋ 导入图片 / 视频')
        self.add_button.clicked.connect(self.pick_files)
        self.folder_button = QPushButton('导入文件夹')
        self.folder_button.clicked.connect(self.pick_folder)
        self.remove_button = QPushButton('移除所选')
        self.remove_button.clicked.connect(self.remove_selected)
        self.clear_button = QPushButton('清空')
        self.clear_button.clicked.connect(self.clear_queue)
        for b in [self.add_button, self.folder_button, self.remove_button, self.clear_button]:
            toolbar.addWidget(b)
        ll.addLayout(toolbar)
        self.drop_label = QLabel('将图片、视频或文件夹一起拖拽到这里\n支持混合批量处理，文件夹自动扫描子文件夹')
        self.drop_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.drop_label.setObjectName('drop')
        self.drop_label.setMinimumHeight(72)
        ll.addWidget(self.drop_label)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(['图片 / 视频 · 双击查看结果或详情', '状态', '进度'])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(1, 90)
        self.table.setColumnWidth(2, 80)
        self.table.verticalHeader().hide()
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.cellDoubleClicked.connect(self.show_result)
        ll.addWidget(self.table, 1)
        previews = QHBoxLayout()
        self.original = self.make_preview(previews, '原图 / 原视频')
        self.depth = self.make_preview(previews, '深度 · 近白远黑')
        ll.addLayout(previews)
        body.addWidget(left)
        right = QWidget()
        right.setMaximumWidth(340)
        rl = QVBoxLayout(right)
        rl.setContentsMargins(12, 0, 0, 0)
        box = QGroupBox('转换设置')
        form = QFormLayout(box)
        form.setSpacing(16)
        self.device = QComboBox()
        self.device.addItem('自动（优先 NVIDIA GPU）', 'auto')
        self.device.addItem('NVIDIA GPU / CUDA', 'cuda')
        self.device.addItem('CPU（兼容模式）', 'cpu')
        form.addRow('计算设备', self.device)
        self.video_mode = QComboBox()
        self.video_mode.addItem('快速（逐帧估计）', 'fast')
        self.video_mode.addItem('稳定（视频时序模型）', 'stable')
        self.video_mode.setCurrentIndex(1)
        form.addRow('视频模式', self.video_mode)
        self.quality = QComboBox()
        for name, size in [('快速 · 392', 392), ('均衡 · 518', 518), ('精细 · 756', 756)]:
            self.quality.addItem(name, size)
        self.quality.setCurrentIndex(1)
        form.addRow('推理精度', self.quality)
        for combo in [self.device, self.video_mode, self.quality]:
            combo.setMinimumContentsLength(10)
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.invert = QCheckBox('反转黑白（近黑远白）')
        form.addRow(self.invert)
        self.audio = QCheckBox('保留原视频音频')
        self.audio.setChecked(True)
        form.addRow(self.audio)
        self.smooth = QCheckBox('快速模式轻度平滑（可能拖影）')
        form.addRow(self.smooth)
        rl.addWidget(box)
        rl.addWidget(QLabel('输出文件夹'))
        self.output = QLineEdit(self.settings.value('output', str(Path.home() / 'Videos' / 'DepthVideo')))
        rl.addWidget(self.output)
        self.choose_output = QPushButton('选择输出文件夹…')
        self.choose_output.clicked.connect(self.pick_output)
        rl.addWidget(self.choose_output)
        open_button = QPushButton('打开输出文件夹')
        open_button.clicked.connect(self.open_output)
        rl.addWidget(open_button)
        info = QLabel('图片 → 黑白深度 PNG，保持尺寸\n视频 → MP4，保留标称帧率\n视频奇数尺寸补齐 1 像素\n\n音频、时间平滑仅用于视频。\n自动避免覆盖已有文件。\n\n首次使用下载约 100 MB 模型，\n随附模型时可离线使用。\n图片和视频均不上传。')
        info.setWordWrap(True)
        info.setObjectName('hint')
        rl.addWidget(info)
        rl.addStretch()
        self.start = QPushButton('开始批量转换')
        self.start.setObjectName('primary')
        self.start.setMinimumHeight(48)
        self.start.clicked.connect(self.start_queue)
        rl.addWidget(self.start)
        self.cancel = QPushButton('取消队列')
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self.cancel_queue)
        rl.addWidget(self.cancel)
        settings_scroll = QScrollArea()
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setWidget(right)
        settings_scroll.setMinimumWidth(310)
        settings_scroll.setMaximumWidth(360)
        settings_scroll.setStyleSheet('QScrollArea { border: none; }')
        # Keep the main actions visible even on a short display.
        rl.removeWidget(self.start)
        rl.removeWidget(self.cancel)
        right_panel = QWidget()
        right_panel.setMaximumWidth(360)
        actions = QVBoxLayout(right_panel)
        actions.setContentsMargins(0, 0, 0, 0)
        actions.addWidget(settings_scroll, 1)
        actions.addWidget(self.start)
        actions.addWidget(self.cancel)
        body.addWidget(right_panel)
        body.setSizes([820, 310])
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        layout.addWidget(self.progress_bar)
        self.status_label = QLabel('就绪 · 添加图片或视频后开始转换')
        layout.addWidget(self.status_label)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(70)
        self.log.setPlaceholderText('运行日志')
        layout.addWidget(self.log)

    def make_preview(self, container, title):
        group = QVBoxLayout()
        group.addWidget(QLabel(title))
        image = QLabel('等待预览')
        image.setObjectName('preview')
        image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        image.setMinimumSize(200, 120)
        image.setMaximumHeight(210)
        group.addWidget(image)
        container.addLayout(group)
        return image

    def busy(self):
        return self.worker is not None and self.worker.isRunning()

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls() and not self.busy():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if not self.busy():
            self.add_paths([u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()])
            event.acceptProposedAction()

    def add_paths(self, entries):
        if self.busy():
            return
        found = []
        for entry in entries:
            p = Path(entry)
            if p.is_dir():
                found.extend(str(f.resolve()) for f in sorted(p.rglob('*')) if f.is_file() and f.suffix.lower() in MEDIA_EXTENSIONS)
            elif p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS:
                found.append(str(p.resolve()))
        existing = {os.path.normcase(p) for p in self.paths}
        added = 0
        for path in found:
            if os.path.normcase(path) in existing:
                continue
            existing.add(os.path.normcase(path))
            self.paths.append(path)
            row = self.table.rowCount()
            self.table.insertRow(row)
            kind = '图片' if Path(path).suffix.lower() in IMAGE_EXTENSIONS else '视频'
            for col, text in enumerate([f'{kind} · {Path(path).name}', '等待', '—']):
                item = QTableWidgetItem(text)
                item.setToolTip(path)
                self.table.setItem(row, col, item)
            added += 1
        self.status_label.setText(f'本次添加 {added} 个文件 · 队列共 {len(self.paths)} 个')

    def pick_files(self):
        patterns = lambda extensions: ' '.join('*' + ext for ext in sorted(extensions))
        filters = f'图片和视频 ({patterns(MEDIA_EXTENSIONS)});;图片 ({patterns(IMAGE_EXTENSIONS)});;视频 ({patterns(VIDEO_EXTENSIONS)});;所有文件 (*)'
        files, _ = QFileDialog.getOpenFileNames(self, '批量选择图片和视频', '', filters)
        self.add_paths(files)

    def pick_folder(self):
        folder = QFileDialog.getExistingDirectory(self, '导入整个文件夹')
        if folder:
            self.add_paths([folder])

    def pick_output(self):
        folder = QFileDialog.getExistingDirectory(self, '选择输出目录', self.output.text())
        if folder:
            self.output.setText(folder)

    def open_output(self):
        p = Path(self.output.text().strip()).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p.resolve())))

    def clear_queue(self):
        if not self.busy():
            self.paths.clear()
            self.results.clear()
            self.table.setRowCount(0)

    def remove_selected(self):
        if self.busy():
            return
        for i in sorted({x.row() for x in self.table.selectedIndexes()}, reverse=True):
            self.results.pop(self.paths[i], None)
            self.paths.pop(i)
            self.table.removeRow(i)

    def show_result(self, row, col):
        path = self.paths[row]
        state, detail = self.results.get(path, ('源文件', path))
        if state == '已完成':
            QDesktopServices.openUrl(QUrl.fromLocalFile(detail))
        else:
            QMessageBox.information(self, state, detail or path)

    def start_queue(self):
        jobs = [(i, path) for i, path in enumerate(self.paths) if self.table.item(i, 1).text() != '已完成']
        if not jobs:
            QMessageBox.information(self, '添加文件', '请先添加图片或视频。已完成的项目不会重复转换，移除后可重新添加。')
            return
        if not self.output.text().strip():
            QMessageBox.warning(self, '输出目录', '请选择一个输出文件夹。')
            return
        output = Path(self.output.text().strip()).expanduser().resolve()
        try:
            output.mkdir(parents=True, exist_ok=True)
            import tempfile
            with tempfile.TemporaryFile(dir=output):
                pass
        except OSError as exc:
            QMessageBox.warning(self, '无法写入目录', str(exc))
            return
        self.settings.setValue('output', str(output))
        options = Options(str(output), self.device.currentData(), self.quality.currentData(), self.invert.isChecked(), self.audio.isChecked(), .15 if self.smooth.isChecked() else 0, self.video_mode.currentData())
        self.worker = Worker(jobs, options)
        self.worker.status.connect(self.message)
        self.worker.row.connect(self.row_status)
        self.worker.progress.connect(self.on_progress)
        self.worker.preview.connect(self.on_preview)
        self.worker.finished.connect(self.finished)
        for i, _ in jobs:
            self.table.item(i, 1).setText('等待')
            self.table.item(i, 2).setText('—')
        self.set_running(True)
        self.progress_bar.setRange(0, 0)
        self.message('正在初始化模型，请稍候…')
        self.worker.start()

    def set_running(self, value):
        for widget in [self.start, self.add_button, self.folder_button, self.clear_button, self.remove_button,
                       self.device, self.video_mode, self.quality, self.invert, self.audio, self.smooth, self.output, self.choose_output]:
            widget.setEnabled(not value)
        self.cancel.setEnabled(value)

    def cancel_queue(self):
        if self.busy():
            self.worker.cancel_event.set()
            self.cancel.setEnabled(False)
            self.message('正在取消…模型下载或加载阶段结束后会响应取消。')

    def message(self, text):
        self.status_label.setText(text)
        self.log.appendPlainText(text)

    def row_status(self, index, state, detail):
        self.table.item(index, 1).setText(state)
        self.table.item(index, 1).setForeground(QColor('#6ee7b7' if state == '已完成' else '#fca5a5' if state == '失败' else '#cbd5e1'))
        self.results[self.paths[index]] = (state, detail)
        self.table.item(index, 1).setToolTip(detail)
        if state == '已完成':
            self.table.item(index, 2).setText('100%')

    def on_progress(self, index, done, total, speed):
        pct = min(100, int(done / total * 100)) if total else 0
        self.table.item(index, 2).setText(f'{pct}%' if total else str(done))
        self.progress_bar.setRange(0, 100 if total else 0)
        self.progress_bar.setValue(pct)
        if Path(self.paths[index]).suffix.lower() in IMAGE_EXTENSIONS:
            self.status_label.setText(f'{Path(self.paths[index]).name} · 图片深度转换 · {pct}%')
            return
        remaining = f' · 预计剩余 {(max(0, total - done) / speed):.0f} 秒' if total and speed else ''
        self.status_label.setText(f'{Path(self.paths[index]).name} · {done}/{total or "?"} 帧 · {speed:.1f} 帧/秒{remaining}')

    def on_preview(self, original, depth):
        for widget, img in [(self.original, original), (self.depth, depth)]:
            widget.setPixmap(QPixmap.fromImage(img).scaled(widget.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation))

    def finished(self):
        self.set_running(False)
        self.progress_bar.setRange(0, 100)
        for i in range(self.table.rowCount()):
            if self.table.item(i, 1).text() == '等待':
                self.table.item(i, 1).setText('未处理')
        complete = sum(self.table.item(i, 1).text() == '已完成' for i in range(self.table.rowCount()))
        failed = sum(self.table.item(i, 1).text() == '失败' for i in range(self.table.rowCount()))
        self.message(f'已完成 {complete} 个 · 失败 {failed} 个 · 未完成的文件可再次开始转换')

    def closeEvent(self, event):
        if self.busy():
            self.cancel_queue()
            QMessageBox.information(self, '正在停止', '正在停止当前任务并清理临时文件，请稍后再次关闭窗口。')
            event.ignore()
        else:
            event.accept()

STYLE = '''
QWidget { background: #101722; color: #e2e8f0; font-family: "Microsoft YaHei UI"; font-size: 13px; }
QLabel#title { font-size: 27px; font-weight: 700; color: #f8fafc; }
QLabel#subtitle, QLabel#hint { color: #94a3b8; }
QLabel#hint { padding: 14px 0; line-height: 1.5; }
QLabel#drop { background: #162635; border: 1px dashed #437b89; border-radius: 10px; color: #8ccbbb; }
QLabel#preview { background: #080e16; border: 1px solid #2b3b50; border-radius: 8px; color: #64748b; }
QPushButton { background: #223247; border: 1px solid #35465e; border-radius: 6px; padding: 9px 12px; }
QPushButton:hover { background: #30455e; }
QPushButton:disabled { color: #64748b; background: #192333; border-color: #253145; }
QPushButton#primary { background: #38cfa0; color: #06251d; font-size: 16px; font-weight: bold; border: none; }
QPushButton#primary:disabled { background: #235848; color: #83a399; }
QLineEdit, QComboBox { background: #172334; border: 1px solid #35465e; border-radius: 5px; padding: 8px; }
QTableWidget { background: #131e2c; border: 1px solid #293a50; border-radius: 8px; gridline-color: #26354a; selection-background-color: #244a55; }
QHeaderView::section { background: #1b2a3c; color: #94a3b8; border: none; padding: 9px; }
QGroupBox { border: 1px solid #2b3b50; border-radius: 8px; margin-top: 12px; padding: 18px 10px 10px; }
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; color: #b6c8dc; }
QProgressBar { background: #1b2a3c; border: none; border-radius: 5px; text-align: center; height: 14px; }
QProgressBar::chunk { background: #36be97; border-radius: 5px; }
QPlainTextEdit { background: #0c131d; border: 1px solid #26354a; border-radius: 6px; color: #91a5bd; }
'''

def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    app.setStyleSheet(STYLE)
    window = Window()
    available = app.primaryScreen().availableGeometry()
    window.resize(min(1180, available.width() - 40), min(850, available.height() - 60))
    # Deterministic offline diagnostic for validating a distributed build.
    if len(sys.argv) >= 3 and sys.argv[1] in ('--self-test', '--self-test-cpu'):
        import cv2
        import numpy as np
        import json
        from PySide6.QtCore import QTimer
        destination = Path(sys.argv[2]).resolve()
        destination.mkdir(parents=True, exist_ok=True)
        source = destination / '测试场景.mp4'
        writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*'mp4v'), 6, (320, 180))
        for i in range(6):
            frame = np.zeros((180, 320, 3), dtype=np.uint8)
            frame[:] = (180, 120, 60)
            cv2.rectangle(frame, (0, 100), (320, 180), (60, 100, 60), -1)
            cv2.circle(frame, (100 + i * 10, 90), 40, (40, 40, 220), -1)
            writer.write(frame)
        writer.release()
        bad = destination / '损坏视频.mp4'
        bad.write_bytes(b'corrupt diagnostic input')
        import shutil
        second = destination / '第二段视频.mp4'
        shutil.copy2(source, second)
        from PIL import Image
        still = destination / '静态 场景.PNG'
        canvas = Image.new('RGBA', (321, 181), (255, 255, 255, 0))
        canvas.paste(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), (0, 0))
        canvas.save(still)
        jpg = destination / '静态 场景.jpg'
        canvas.convert('RGB').save(jpg)
        bad_image = destination / '损坏图片.jpg'
        bad_image.write_bytes(b'corrupt diagnostic image')
        window.settings = QSettings('DepthVideo', 'Diagnostic')
        window.output.setText(str(destination / 'results'))
        window.device.setCurrentIndex(2 if sys.argv[1] == '--self-test-cpu' else 0)
        window.quality.setCurrentIndex(0)
        if sys.argv[1] == '--self-test-cpu':
            window.quality.addItem('自检 · 196', 196)
            window.quality.setCurrentIndex(window.quality.count() - 1)
        window.add_paths([str(source), str(bad), str(second), str(still), str(bad_image), str(jpg), str(source), str(still)])
        window.show()
        def diagnostic_done():
            report = {
                'frozen': bool(getattr(sys, 'frozen', False)),
                'jobs': [{'file': p, 'state': window.table.item(i, 1).text(),
                          'detail': window.results.get(p, ('', ''))[1]} for i, p in enumerate(window.paths)],
                'log': window.log.toPlainText(),
            }
            states = [j['state'] for j in report['jobs']]
            report['passed'] = states == ['已完成', '失败', '已完成', '已完成', '失败', '已完成']
            (destination / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
            window.grab().save(str(destination / '界面.png'))
            app.exit(0 if report['passed'] else 1)
        def diagnostic_start():
            window.start_queue()
            window.worker.finished.connect(diagnostic_done)
        QTimer.singleShot(100, diagnostic_start)
        sys.exit(app.exec())
    window.show()
    window.add_paths(sys.argv[1:])
    sys.exit(app.exec())

if __name__ == '__main__':
    main()
