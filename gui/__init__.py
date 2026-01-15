"""
Dental Crown Segmentation GUI Package.

Components:
- DentalSegmentationGUI: Main application window
- MeshViewer: 3D mesh visualization
- DropZone: Drag & drop zone for STL files
"""

from .main_window import DentalSegmentationGUI, MeshViewer, DropZone, main

__all__ = ['DentalSegmentationGUI', 'MeshViewer', 'DropZone', 'main']
