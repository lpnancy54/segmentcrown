"""
Mesh processing utilities for dental crown segmentation.

Handles STL/OBJ/PLY file loading, feature extraction, and tooth mesh export.
"""

import numpy as np
import os
from typing import Tuple, Dict, List, Optional

try:
    import trimesh
except ImportError:
    trimesh = None

try:
    import vtk
    from vtk.util import numpy_support
except ImportError:
    vtk = None


# FDI (Fédération Dentaire Internationale) tooth numbering
# Maxillaire (Upper jaw)
UPPER_TEETH = {
    1: "18",  # Upper right third molar (wisdom)
    2: "17",  # Upper right second molar
    3: "16",  # Upper right first molar
    4: "15",  # Upper right second premolar
    5: "14",  # Upper right first premolar
    6: "13",  # Upper right canine
    7: "12",  # Upper right lateral incisor
    8: "11",  # Upper right central incisor
    9: "21",  # Upper left central incisor
    10: "22", # Upper left lateral incisor
    11: "23", # Upper left canine
    12: "24", # Upper left first premolar
    13: "25", # Upper left second premolar
    14: "26", # Upper left first molar
}

# Mandibulaire (Lower jaw)
LOWER_TEETH = {
    1: "48",  # Lower right third molar (wisdom)
    2: "47",  # Lower right second molar
    3: "46",  # Lower right first molar
    4: "45",  # Lower right second premolar
    5: "44",  # Lower right first premolar
    6: "43",  # Lower right canine
    7: "42",  # Lower right lateral incisor
    8: "41",  # Lower right central incisor
    9: "31",  # Lower left central incisor
    10: "32", # Lower left lateral incisor
    11: "33", # Lower left canine
    12: "34", # Lower left first premolar
    13: "35", # Lower left second premolar
    14: "36", # Lower left first molar
}

# Tooth type names
TOOTH_TYPES = {
    "11": "Incisive_centrale_droite",
    "12": "Incisive_laterale_droite",
    "13": "Canine_droite",
    "14": "Premiere_premolaire_droite",
    "15": "Deuxieme_premolaire_droite",
    "16": "Premiere_molaire_droite",
    "17": "Deuxieme_molaire_droite",
    "18": "Dent_de_sagesse_droite",
    "21": "Incisive_centrale_gauche",
    "22": "Incisive_laterale_gauche",
    "23": "Canine_gauche",
    "24": "Premiere_premolaire_gauche",
    "25": "Deuxieme_premolaire_gauche",
    "26": "Premiere_molaire_gauche",
    "27": "Deuxieme_molaire_gauche",
    "28": "Dent_de_sagesse_gauche",
    "31": "Incisive_centrale_gauche",
    "32": "Incisive_laterale_gauche",
    "33": "Canine_gauche",
    "34": "Premiere_premolaire_gauche",
    "35": "Deuxieme_premolaire_gauche",
    "36": "Premiere_molaire_gauche",
    "37": "Deuxieme_molaire_gauche",
    "38": "Dent_de_sagesse_gauche",
    "41": "Incisive_centrale_droite",
    "42": "Incisive_laterale_droite",
    "43": "Canine_droite",
    "44": "Premiere_premolaire_droite",
    "45": "Deuxieme_premolaire_droite",
    "46": "Premiere_molaire_droite",
    "47": "Deuxieme_molaire_droite",
    "48": "Dent_de_sagesse_droite",
}


def get_tooth_name(class_id: int, is_upper: bool = True) -> str:
    """
    Get tooth name from class ID.

    Args:
        class_id: Class ID from segmentation (1-14)
        is_upper: True for maxillaire, False for mandibulaire

    Returns:
        Tooth name string (e.g., "11_Incisive_centrale_droite")
    """
    if class_id == 0:
        return "Gencive"

    teeth_map = UPPER_TEETH if is_upper else LOWER_TEETH
    if class_id in teeth_map:
        fdi_number = teeth_map[class_id]
        tooth_type = TOOTH_TYPES.get(fdi_number, f"Dent_{fdi_number}")
        return f"{fdi_number}_{tooth_type}"

    return f"Dent_{class_id}"


def load_mesh(file_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Load mesh from STL, OBJ, or PLY file.

    Args:
        file_path: Path to mesh file

    Returns:
        Tuple of (vertices, faces, normals)
    """
    if trimesh is None:
        raise ImportError("trimesh is required. Install with: pip install trimesh")

    mesh = trimesh.load(file_path)

    if isinstance(mesh, trimesh.Scene):
        # Combine all meshes in the scene
        meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if meshes:
            mesh = trimesh.util.concatenate(meshes)
        else:
            raise ValueError(f"No valid mesh found in {file_path}")

    vertices = np.array(mesh.vertices, dtype=np.float32)
    faces = np.array(mesh.faces, dtype=np.int32)
    normals = np.array(mesh.face_normals, dtype=np.float32)

    return vertices, faces, normals


def compute_cell_features(vertices: np.ndarray, faces: np.ndarray,
                          normals: np.ndarray) -> np.ndarray:
    """
    Compute features for each cell (triangle) in the mesh.

    Features (15 total):
    - Cell vertices: 9 values (3 vertices × 3 coordinates)
    - Cell normal: 3 values
    - Relative position (centroid): 3 values

    Args:
        vertices: (N, 3) array of vertex positions
        faces: (M, 3) array of face indices
        normals: (M, 3) array of face normals

    Returns:
        (M, 15) array of features
    """
    num_faces = faces.shape[0]

    # Get cell vertices
    v0 = vertices[faces[:, 0]]  # (M, 3)
    v1 = vertices[faces[:, 1]]  # (M, 3)
    v2 = vertices[faces[:, 2]]  # (M, 3)

    # Compute centroid
    centroid = (v0 + v1 + v2) / 3.0

    # Compute mesh center for relative position
    mesh_center = np.mean(centroid, axis=0, keepdims=True)

    # Relative position
    rel_pos = centroid - mesh_center

    # Normalize
    max_dist = np.max(np.linalg.norm(rel_pos, axis=1))
    if max_dist > 0:
        rel_pos = rel_pos / max_dist

    # Flatten vertices
    cell_vertices = np.concatenate([v0, v1, v2], axis=1)  # (M, 9)

    # Combine features
    features = np.concatenate([
        cell_vertices,  # 9 features
        normals,        # 3 features
        rel_pos         # 3 features
    ], axis=1)  # (M, 15)

    return features.astype(np.float32)


def mesh_to_features(file_path: str, max_cells: int = 10000) -> Tuple[np.ndarray, dict]:
    """
    Convert mesh file to feature array for neural network input.

    Args:
        file_path: Path to mesh file
        max_cells: Maximum number of cells (downsample if exceeded)

    Returns:
        Tuple of (features, mesh_info)
        - features: (1, 15, num_cells) array
        - mesh_info: dict with vertices, faces, normals for reconstruction
    """
    vertices, faces, normals = load_mesh(file_path)

    # Downsample if necessary
    num_cells = faces.shape[0]
    selected_indices = None

    if num_cells > max_cells:
        selected_indices = np.random.choice(num_cells, max_cells, replace=False)
        selected_indices = np.sort(selected_indices)
        faces = faces[selected_indices]
        normals = normals[selected_indices]
        num_cells = max_cells

    # Compute features
    features = compute_cell_features(vertices, faces, normals)

    # Normalize vertex coordinates
    mesh_center = np.mean(vertices, axis=0)
    vertices_centered = vertices - mesh_center
    max_extent = np.max(np.abs(vertices_centered))
    if max_extent > 0:
        features[:, :9] = features[:, :9] - np.tile(mesh_center, 3)
        features[:, :9] = features[:, :9] / max_extent

    # Reshape for batch input: (1, 15, num_cells)
    features = features.T[np.newaxis, :, :]

    mesh_info = {
        'vertices': vertices,
        'faces': faces,
        'normals': normals,
        'selected_indices': selected_indices,
        'mesh_center': mesh_center,
        'max_extent': max_extent,
        'original_num_cells': num_cells
    }

    return features, mesh_info


def extract_tooth_mesh(vertices: np.ndarray, faces: np.ndarray,
                       labels: np.ndarray, tooth_class: int) -> Optional[trimesh.Trimesh]:
    """
    Extract mesh for a specific tooth class.

    Args:
        vertices: Original mesh vertices
        faces: Original mesh faces
        labels: Per-face class labels
        tooth_class: Class ID to extract

    Returns:
        trimesh.Trimesh object or None if no faces found
    """
    if trimesh is None:
        raise ImportError("trimesh is required")

    # Find faces belonging to this tooth
    tooth_mask = labels == tooth_class
    tooth_faces = faces[tooth_mask]

    if len(tooth_faces) == 0:
        return None

    # Get unique vertices used by these faces
    unique_vertices = np.unique(tooth_faces.flatten())

    # Create vertex mapping
    vertex_map = {old_idx: new_idx for new_idx, old_idx in enumerate(unique_vertices)}

    # Create new vertex array
    new_vertices = vertices[unique_vertices]

    # Remap face indices
    new_faces = np.array([[vertex_map[v] for v in face] for face in tooth_faces])

    # Create mesh
    tooth_mesh = trimesh.Trimesh(vertices=new_vertices, faces=new_faces)

    # Clean up the mesh
    tooth_mesh.remove_degenerate_faces()
    tooth_mesh.remove_duplicate_faces()

    return tooth_mesh


def save_tooth_stl(mesh: trimesh.Trimesh, output_path: str) -> bool:
    """
    Save tooth mesh as STL file.

    Args:
        mesh: trimesh.Trimesh object
        output_path: Output file path

    Returns:
        True if successful
    """
    if mesh is None or len(mesh.faces) == 0:
        return False

    # Ensure directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Export as STL
    mesh.export(output_path, file_type='stl')

    return True


def segment_and_export_teeth(input_file: str, labels: np.ndarray,
                             output_dir: str, is_upper: bool = True) -> Dict[str, str]:
    """
    Segment mesh by labels and export each tooth as separate STL.

    Args:
        input_file: Path to input mesh file
        labels: Per-face class labels from segmentation
        output_dir: Output directory (Maxillaire or Mandibulaire)
        is_upper: True for maxillaire, False for mandibulaire

    Returns:
        Dict mapping tooth names to output file paths
    """
    vertices, faces, normals = load_mesh(input_file)

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    exported_files = {}
    unique_labels = np.unique(labels)

    for class_id in unique_labels:
        if class_id == 0:  # Skip gingiva
            continue

        tooth_name = get_tooth_name(class_id, is_upper)
        output_path = os.path.join(output_dir, f"{tooth_name}.stl")

        tooth_mesh = extract_tooth_mesh(vertices, faces, labels, class_id)

        if tooth_mesh is not None and save_tooth_stl(tooth_mesh, output_path):
            exported_files[tooth_name] = output_path

    return exported_files


def detect_jaw_type(vertices: np.ndarray) -> str:
    """
    Detect if mesh is maxillaire (upper) or mandibulaire (lower).

    Uses the curvature and orientation of the dental arch.

    Args:
        vertices: Mesh vertices

    Returns:
        'upper' or 'lower'
    """
    # Simple heuristic: check the overall curvature direction
    # Upper jaw typically curves downward (convex when viewed from below)
    # Lower jaw typically curves upward (convex when viewed from above)

    center = np.mean(vertices, axis=0)

    # Calculate average z-coordinate relative to center
    z_coords = vertices[:, 2] - center[2]

    # Sample points near the edges vs center
    x_coords = vertices[:, 0] - center[0]
    edge_mask = np.abs(x_coords) > np.std(x_coords)
    center_mask = ~edge_mask

    if np.sum(edge_mask) > 0 and np.sum(center_mask) > 0:
        edge_z_mean = np.mean(z_coords[edge_mask])
        center_z_mean = np.mean(z_coords[center_mask])

        # If edges are higher than center (in z), it's typically upper jaw
        if edge_z_mean > center_z_mean:
            return 'upper'
        else:
            return 'lower'

    return 'upper'  # Default to upper


def preprocess_mesh_for_segmentation(mesh_path: str,
                                     target_faces: int = 10000) -> Tuple[np.ndarray, dict]:
    """
    Full preprocessing pipeline for mesh segmentation.

    Args:
        mesh_path: Path to input mesh
        target_faces: Target number of faces

    Returns:
        Tuple of (features_tensor, mesh_info)
    """
    import torch

    features, mesh_info = mesh_to_features(mesh_path, max_cells=target_faces)

    # Detect jaw type
    mesh_info['jaw_type'] = detect_jaw_type(mesh_info['vertices'])

    # Convert to tensor
    features_tensor = torch.from_numpy(features).float()

    return features_tensor, mesh_info
