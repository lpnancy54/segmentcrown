"""
Main GUI window for dental crown segmentation.

Features:
- Drag & drop STL files
- 3D mesh visualization
- Automatic tooth segmentation using MeshSegNet/iMeshSegNet
- Export individual teeth as STL to Maxillaire/Mandibulaire folders
"""

import sys
import os
from pathlib import Path
from typing import Optional, Dict, List

from PyQt5.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QProgressBar,
    QComboBox, QGroupBox, QListWidget, QListWidgetItem,
    QSplitter, QMessageBox, QFrame, QStatusBar,
    QApplication, QCheckBox, QSpinBox
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QMimeData
from PyQt5.QtGui import QDragEnterEvent, QDropEvent, QFont

import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.mesh_utils import (
    load_mesh, mesh_to_features, segment_and_export_teeth,
    detect_jaw_type, get_tooth_name, preprocess_mesh_for_segmentation
)


class SegmentationWorker(QThread):
    """Background worker for mesh segmentation."""

    progress = pyqtSignal(int, str)
    finished = pyqtSignal(dict)
    error = pyqtSignal(str)

    def __init__(self, mesh_path: str, output_dir: str, jaw_type: str = 'auto',
                 model_type: str = 'imeshsegnet', device: str = 'cpu'):
        super().__init__()
        self.mesh_path = mesh_path
        self.output_dir = output_dir
        self.jaw_type = jaw_type
        self.model_type = model_type
        self.device = device

    def run(self):
        try:
            import torch
            from models.meshsegnet import get_pretrained_model

            self.progress.emit(10, "Chargement du maillage...")

            # Load and preprocess mesh
            features, mesh_info = preprocess_mesh_for_segmentation(
                self.mesh_path, target_faces=10000
            )

            self.progress.emit(30, "Detection du type de machoire...")

            # Detect or use specified jaw type
            if self.jaw_type == 'auto':
                is_upper = mesh_info['jaw_type'] == 'upper'
            else:
                is_upper = self.jaw_type == 'upper'

            jaw_name = "Maxillaire" if is_upper else "Mandibulaire"
            output_subdir = os.path.join(self.output_dir, jaw_name)

            self.progress.emit(50, f"Segmentation en cours ({jaw_name})...")

            # Load model and run inference
            model = get_pretrained_model(self.model_type,
                                         'upper' if is_upper else 'lower',
                                         self.device)

            features = features.to(self.device)

            with torch.no_grad():
                output = model(features)
                predictions = output.argmax(dim=1).cpu().numpy()[0]

            self.progress.emit(70, "Extraction des dents...")

            # Export each tooth
            exported_files = segment_and_export_teeth(
                self.mesh_path,
                predictions,
                output_subdir,
                is_upper
            )

            self.progress.emit(100, f"Termine! {len(exported_files)} dents exportees.")

            result = {
                'jaw_type': jaw_name,
                'exported_files': exported_files,
                'predictions': predictions,
                'num_teeth': len(exported_files)
            }

            self.finished.emit(result)

        except Exception as e:
            self.error.emit(str(e))


class MeshViewer(QFrame):
    """Simple mesh viewer widget using VTK or vedo."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(400, 400)
        self.setFrameStyle(QFrame.StyledPanel | QFrame.Sunken)
        self.setStyleSheet("background-color: #2d2d2d;")

        layout = QVBoxLayout(self)

        self.info_label = QLabel("Glissez un fichier STL ici\nou cliquez sur 'Charger'")
        self.info_label.setAlignment(Qt.AlignCenter)
        self.info_label.setStyleSheet("color: #888; font-size: 14px;")
        layout.addWidget(self.info_label)

        self.mesh_data = None
        self.vtk_widget = None

    def load_mesh(self, file_path: str):
        """Load and display mesh."""
        try:
            import vedo

            self.mesh_data = vedo.load(file_path)
            self.info_label.setText(f"Maillage charge:\n{Path(file_path).name}\n"
                                   f"Vertices: {self.mesh_data.npoints}\n"
                                   f"Faces: {self.mesh_data.ncells}")
            self.info_label.setStyleSheet("color: #4CAF50; font-size: 12px;")
            return True
        except Exception as e:
            self.info_label.setText(f"Erreur: {str(e)}")
            self.info_label.setStyleSheet("color: #f44336; font-size: 12px;")
            return False

    def show_segmentation(self, mesh_path: str, labels: np.ndarray):
        """Display segmented mesh with colors."""
        try:
            import vedo

            mesh = vedo.load(mesh_path)

            # Create color map for teeth
            colors = []
            unique_labels = np.unique(labels)
            cmap = vedo.color_map(range(15), 'jet')

            mesh.celldata['labels'] = labels
            mesh.cmap('jet', 'labels', on='cells')

            self.mesh_data = mesh
            self.info_label.setText(f"Segmentation terminee\n"
                                   f"{len(unique_labels) - 1} dents detectees")
            self.info_label.setStyleSheet("color: #4CAF50; font-size: 12px;")

        except Exception as e:
            self.info_label.setText(f"Erreur visualisation: {str(e)}")


class DropZone(QFrame):
    """Drop zone for STL files."""

    file_dropped = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAcceptDrops(True)
        self.setMinimumHeight(150)
        self.setFrameStyle(QFrame.StyledPanel | QFrame.Raised)
        self.setStyleSheet("""
            DropZone {
                border: 2px dashed #666;
                border-radius: 10px;
                background-color: #1e1e1e;
            }
            DropZone:hover {
                border-color: #4CAF50;
                background-color: #252525;
            }
        """)

        layout = QVBoxLayout(self)

        self.icon_label = QLabel("🦷")
        self.icon_label.setAlignment(Qt.AlignCenter)
        self.icon_label.setStyleSheet("font-size: 48px;")
        layout.addWidget(self.icon_label)

        self.text_label = QLabel("Glissez vos fichiers STL ici\n(Maxillaire ou Mandibulaire)")
        self.text_label.setAlignment(Qt.AlignCenter)
        self.text_label.setStyleSheet("color: #888; font-size: 14px;")
        layout.addWidget(self.text_label)

    def dragEnterEvent(self, event: QDragEnterEvent):
        if event.mimeData().hasUrls():
            urls = event.mimeData().urls()
            for url in urls:
                if url.toLocalFile().lower().endswith(('.stl', '.obj', '.ply')):
                    event.acceptProposedAction()
                    self.setStyleSheet("""
                        DropZone {
                            border: 2px solid #4CAF50;
                            border-radius: 10px;
                            background-color: #2a3a2a;
                        }
                    """)
                    return
        event.ignore()

    def dragLeaveEvent(self, event):
        self.setStyleSheet("""
            DropZone {
                border: 2px dashed #666;
                border-radius: 10px;
                background-color: #1e1e1e;
            }
        """)

    def dropEvent(self, event: QDropEvent):
        self.setStyleSheet("""
            DropZone {
                border: 2px dashed #666;
                border-radius: 10px;
                background-color: #1e1e1e;
            }
        """)

        for url in event.mimeData().urls():
            file_path = url.toLocalFile()
            if file_path.lower().endswith(('.stl', '.obj', '.ply')):
                self.file_dropped.emit(file_path)


class DentalSegmentationGUI(QMainWindow):
    """Main application window for dental crown segmentation."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Segmentation de Couronnes Dentaires")
        self.setMinimumSize(1200, 800)
        self.setStyleSheet(self._get_stylesheet())

        self.current_file = None
        self.output_dir = os.path.join(os.getcwd(), "output")
        self.segmentation_results = {}

        self._setup_ui()
        self._connect_signals()

    def _get_stylesheet(self) -> str:
        return """
            QMainWindow {
                background-color: #1a1a1a;
            }
            QLabel {
                color: #ddd;
            }
            QPushButton {
                background-color: #3d3d3d;
                color: #fff;
                border: none;
                padding: 10px 20px;
                border-radius: 5px;
                font-size: 13px;
            }
            QPushButton:hover {
                background-color: #4d4d4d;
            }
            QPushButton:pressed {
                background-color: #2d2d2d;
            }
            QPushButton:disabled {
                background-color: #2d2d2d;
                color: #666;
            }
            QPushButton#primary {
                background-color: #4CAF50;
            }
            QPushButton#primary:hover {
                background-color: #5CBF60;
            }
            QPushButton#primary:disabled {
                background-color: #2d5a2d;
            }
            QGroupBox {
                color: #ddd;
                border: 1px solid #3d3d3d;
                border-radius: 5px;
                margin-top: 10px;
                padding-top: 10px;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px;
            }
            QComboBox {
                background-color: #3d3d3d;
                color: #fff;
                border: none;
                padding: 8px;
                border-radius: 5px;
            }
            QComboBox::drop-down {
                border: none;
            }
            QComboBox QAbstractItemView {
                background-color: #3d3d3d;
                color: #fff;
                selection-background-color: #4CAF50;
            }
            QListWidget {
                background-color: #2d2d2d;
                color: #ddd;
                border: 1px solid #3d3d3d;
                border-radius: 5px;
            }
            QListWidget::item {
                padding: 5px;
            }
            QListWidget::item:selected {
                background-color: #4CAF50;
            }
            QProgressBar {
                border: none;
                border-radius: 5px;
                background-color: #2d2d2d;
                text-align: center;
                color: #fff;
            }
            QProgressBar::chunk {
                background-color: #4CAF50;
                border-radius: 5px;
            }
            QStatusBar {
                background-color: #2d2d2d;
                color: #888;
            }
        """

    def _setup_ui(self):
        """Setup the user interface."""
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(10)

        # Left panel - Controls
        left_panel = QWidget()
        left_panel.setMaximumWidth(400)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        # Title
        title = QLabel("Segmentation Dentaire IA")
        title.setStyleSheet("font-size: 20px; font-weight: bold; color: #4CAF50;")
        title.setAlignment(Qt.AlignCenter)
        left_layout.addWidget(title)

        # Drop zone
        self.drop_zone = DropZone()
        left_layout.addWidget(self.drop_zone)

        # File info
        self.file_label = QLabel("Aucun fichier charge")
        self.file_label.setStyleSheet("color: #888;")
        left_layout.addWidget(self.file_label)

        # Load button
        load_btn_layout = QHBoxLayout()
        self.load_btn = QPushButton("Charger un fichier STL")
        self.load_btn.setObjectName("primary")
        load_btn_layout.addWidget(self.load_btn)
        left_layout.addLayout(load_btn_layout)

        # Settings group
        settings_group = QGroupBox("Parametres")
        settings_layout = QVBoxLayout(settings_group)

        # Jaw type selection
        jaw_layout = QHBoxLayout()
        jaw_layout.addWidget(QLabel("Type de machoire:"))
        self.jaw_combo = QComboBox()
        self.jaw_combo.addItems(["Auto-detection", "Maxillaire (haut)", "Mandibulaire (bas)"])
        jaw_layout.addWidget(self.jaw_combo)
        settings_layout.addLayout(jaw_layout)

        # Model selection
        model_layout = QHBoxLayout()
        model_layout.addWidget(QLabel("Modele IA:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(["iMeshSegNet (recommande)", "MeshSegNet"])
        model_layout.addWidget(self.model_combo)
        settings_layout.addLayout(model_layout)

        # Device selection
        device_layout = QHBoxLayout()
        device_layout.addWidget(QLabel("Processeur:"))
        self.device_combo = QComboBox()
        self.device_combo.addItems(["CPU", "GPU (CUDA)"])
        device_layout.addWidget(self.device_combo)
        settings_layout.addLayout(device_layout)

        left_layout.addWidget(settings_group)

        # Output directory
        output_group = QGroupBox("Repertoire de sortie")
        output_layout = QVBoxLayout(output_group)

        self.output_label = QLabel(self.output_dir)
        self.output_label.setStyleSheet("color: #888; font-size: 11px;")
        self.output_label.setWordWrap(True)
        output_layout.addWidget(self.output_label)

        self.change_output_btn = QPushButton("Changer...")
        output_layout.addWidget(self.change_output_btn)

        left_layout.addWidget(output_group)

        # Segment button
        self.segment_btn = QPushButton("Segmenter les dents")
        self.segment_btn.setObjectName("primary")
        self.segment_btn.setEnabled(False)
        self.segment_btn.setMinimumHeight(50)
        self.segment_btn.setStyleSheet("""
            QPushButton#primary {
                font-size: 16px;
                font-weight: bold;
            }
        """)
        left_layout.addWidget(self.segment_btn)

        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        left_layout.addWidget(self.progress_bar)

        self.progress_label = QLabel("")
        self.progress_label.setStyleSheet("color: #888;")
        self.progress_label.setVisible(False)
        left_layout.addWidget(self.progress_label)

        left_layout.addStretch()

        main_layout.addWidget(left_panel)

        # Right panel - Results and visualization
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # Mesh viewer
        viewer_group = QGroupBox("Visualisation 3D")
        viewer_layout = QVBoxLayout(viewer_group)
        self.mesh_viewer = MeshViewer()
        viewer_layout.addWidget(self.mesh_viewer)
        right_layout.addWidget(viewer_group, stretch=2)

        # Results panel
        results_splitter = QSplitter(Qt.Horizontal)

        # Maxillaire results
        max_group = QGroupBox("Maxillaire (Haut)")
        max_layout = QVBoxLayout(max_group)
        self.maxillaire_list = QListWidget()
        max_layout.addWidget(self.maxillaire_list)
        results_splitter.addWidget(max_group)

        # Mandibulaire results
        mand_group = QGroupBox("Mandibulaire (Bas)")
        mand_layout = QVBoxLayout(mand_group)
        self.mandibulaire_list = QListWidget()
        mand_layout.addWidget(self.mandibulaire_list)
        results_splitter.addWidget(mand_group)

        right_layout.addWidget(results_splitter, stretch=1)

        # Export button
        export_layout = QHBoxLayout()
        self.open_folder_btn = QPushButton("Ouvrir le dossier de sortie")
        self.open_folder_btn.setEnabled(False)
        export_layout.addWidget(self.open_folder_btn)
        right_layout.addLayout(export_layout)

        main_layout.addWidget(right_panel, stretch=2)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Pret - Glissez un fichier STL pour commencer")

    def _connect_signals(self):
        """Connect UI signals to slots."""
        self.drop_zone.file_dropped.connect(self._on_file_dropped)
        self.load_btn.clicked.connect(self._on_load_clicked)
        self.segment_btn.clicked.connect(self._on_segment_clicked)
        self.change_output_btn.clicked.connect(self._on_change_output)
        self.open_folder_btn.clicked.connect(self._on_open_folder)

    def _on_file_dropped(self, file_path: str):
        """Handle dropped file."""
        self._load_file(file_path)

    def _on_load_clicked(self):
        """Handle load button click."""
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Charger un maillage dentaire",
            "",
            "Fichiers 3D (*.stl *.obj *.ply);;Tous les fichiers (*.*)"
        )
        if file_path:
            self._load_file(file_path)

    def _load_file(self, file_path: str):
        """Load mesh file."""
        self.current_file = file_path
        self.file_label.setText(f"Fichier: {Path(file_path).name}")
        self.file_label.setStyleSheet("color: #4CAF50;")

        # Load in viewer
        if self.mesh_viewer.load_mesh(file_path):
            self.segment_btn.setEnabled(True)
            self.status_bar.showMessage(f"Fichier charge: {Path(file_path).name}")
        else:
            self.segment_btn.setEnabled(False)
            self.status_bar.showMessage("Erreur lors du chargement du fichier")

    def _on_segment_clicked(self):
        """Start segmentation process."""
        if not self.current_file:
            return

        # Determine settings
        jaw_map = {'Auto-detection': 'auto', 'Maxillaire (haut)': 'upper', 'Mandibulaire (bas)': 'lower'}
        jaw_type = jaw_map[self.jaw_combo.currentText()]

        model_map = {'iMeshSegNet (recommande)': 'imeshsegnet', 'MeshSegNet': 'meshsegnet'}
        model_type = model_map[self.model_combo.currentText()]

        device = 'cuda' if self.device_combo.currentText() == 'GPU (CUDA)' else 'cpu'

        # Check CUDA availability
        if device == 'cuda':
            import torch
            if not torch.cuda.is_available():
                QMessageBox.warning(self, "GPU non disponible",
                                   "CUDA n'est pas disponible. Utilisation du CPU.")
                device = 'cpu'

        # Start worker
        self.worker = SegmentationWorker(
            self.current_file,
            self.output_dir,
            jaw_type,
            model_type,
            device
        )

        self.worker.progress.connect(self._on_progress)
        self.worker.finished.connect(self._on_segmentation_finished)
        self.worker.error.connect(self._on_segmentation_error)

        # Update UI
        self.segment_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_label.setVisible(True)
        self.progress_bar.setValue(0)

        self.worker.start()

    def _on_progress(self, value: int, message: str):
        """Update progress display."""
        self.progress_bar.setValue(value)
        self.progress_label.setText(message)
        self.status_bar.showMessage(message)

    def _on_segmentation_finished(self, result: dict):
        """Handle segmentation completion."""
        self.progress_bar.setVisible(False)
        self.progress_label.setVisible(False)
        self.segment_btn.setEnabled(True)
        self.open_folder_btn.setEnabled(True)

        jaw_type = result['jaw_type']
        exported_files = result['exported_files']

        # Update appropriate list
        if jaw_type == "Maxillaire":
            target_list = self.maxillaire_list
        else:
            target_list = self.mandibulaire_list

        target_list.clear()
        for tooth_name, file_path in sorted(exported_files.items()):
            item = QListWidgetItem(f"✓ {tooth_name}")
            item.setToolTip(file_path)
            target_list.addItem(item)

        # Show success message
        msg = f"Segmentation terminee!\n\n"
        msg += f"Type: {jaw_type}\n"
        msg += f"Dents exportees: {result['num_teeth']}\n"
        msg += f"\nFichiers sauvegardes dans:\n{os.path.join(self.output_dir, jaw_type)}"

        QMessageBox.information(self, "Succes", msg)

        self.status_bar.showMessage(f"Segmentation terminee - {result['num_teeth']} dents exportees")

    def _on_segmentation_error(self, error_msg: str):
        """Handle segmentation error."""
        self.progress_bar.setVisible(False)
        self.progress_label.setVisible(False)
        self.segment_btn.setEnabled(True)

        QMessageBox.critical(self, "Erreur", f"Erreur lors de la segmentation:\n\n{error_msg}")
        self.status_bar.showMessage("Erreur lors de la segmentation")

    def _on_change_output(self):
        """Change output directory."""
        dir_path = QFileDialog.getExistingDirectory(
            self,
            "Choisir le repertoire de sortie",
            self.output_dir
        )
        if dir_path:
            self.output_dir = dir_path
            self.output_label.setText(dir_path)

    def _on_open_folder(self):
        """Open output folder in file explorer."""
        import subprocess
        import platform

        path = self.output_dir

        if platform.system() == 'Windows':
            os.startfile(path)
        elif platform.system() == 'Darwin':
            subprocess.run(['open', path])
        else:
            subprocess.run(['xdg-open', path])


def main():
    """Main entry point."""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')

    # Set dark palette
    from PyQt5.QtGui import QPalette, QColor
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(26, 26, 26))
    palette.setColor(QPalette.WindowText, QColor(221, 221, 221))
    palette.setColor(QPalette.Base, QColor(45, 45, 45))
    palette.setColor(QPalette.AlternateBase, QColor(53, 53, 53))
    palette.setColor(QPalette.ToolTipBase, QColor(26, 26, 26))
    palette.setColor(QPalette.ToolTipText, QColor(221, 221, 221))
    palette.setColor(QPalette.Text, QColor(221, 221, 221))
    palette.setColor(QPalette.Button, QColor(53, 53, 53))
    palette.setColor(QPalette.ButtonText, QColor(221, 221, 221))
    palette.setColor(QPalette.BrightText, Qt.red)
    palette.setColor(QPalette.Link, QColor(76, 175, 80))
    palette.setColor(QPalette.Highlight, QColor(76, 175, 80))
    palette.setColor(QPalette.HighlightedText, Qt.black)
    app.setPalette(palette)

    window = DentalSegmentationGUI()
    window.show()

    sys.exit(app.exec_())


if __name__ == '__main__':
    main()
