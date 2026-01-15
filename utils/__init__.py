"""
Mesh Processing Utilities Package.

Functions for loading, processing, and exporting dental meshes.
"""

from .mesh_utils import (
    load_mesh,
    mesh_to_features,
    extract_tooth_mesh,
    save_tooth_stl,
    get_tooth_name,
    segment_and_export_teeth,
    detect_jaw_type,
    preprocess_mesh_for_segmentation,
    compute_cell_features,
    UPPER_TEETH,
    LOWER_TEETH,
    TOOTH_TYPES
)

__all__ = [
    'load_mesh',
    'mesh_to_features',
    'extract_tooth_mesh',
    'save_tooth_stl',
    'get_tooth_name',
    'segment_and_export_teeth',
    'detect_jaw_type',
    'preprocess_mesh_for_segmentation',
    'compute_cell_features',
    'UPPER_TEETH',
    'LOWER_TEETH',
    'TOOTH_TYPES'
]
