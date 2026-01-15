#!/usr/bin/env python3
"""
Dental Crown Segmentation GUI - Main Entry Point

Application pour la segmentation automatique de couronnes dentaires
utilisant des modeles d'IA (MeshSegNet/iMeshSegNet).

Fonctionnalites:
- Glisser-deposer des fichiers STL (moulages dentaires)
- Detection automatique maxillaire/mandibulaire
- Segmentation IA des dents individuelles
- Export STL de chaque couronne dans Maxillaire/ ou Mandibulaire/

Usage:
    python run_gui.py

Requirements:
    pip install -r requirements.txt

Modeles IA disponibles:
    - MeshSegNet: https://github.com/Tai-Hsien/MeshSegNet
    - iMeshSegNet: Version amelioree avec attention
    - ToothGroupNetwork: https://github.com/limhoyeon/ToothGroupNetwork
"""

import sys
import os
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def check_dependencies():
    """Check if all required dependencies are installed."""
    missing = []

    try:
        import PyQt5
    except ImportError:
        missing.append('PyQt5')

    try:
        import numpy
    except ImportError:
        missing.append('numpy')

    try:
        import torch
    except ImportError:
        missing.append('torch')

    try:
        import trimesh
    except ImportError:
        missing.append('trimesh')

    if missing:
        print("Dependances manquantes:")
        for dep in missing:
            print(f"  - {dep}")
        print("\nInstallez avec:")
        print("  pip install -r requirements.txt")
        return False

    return True


def check_models():
    """Check if model weights are available."""
    models_dir = project_root / 'models' / 'weights'

    if not models_dir.exists() or not any(models_dir.glob('*.pth')):
        print("\nATTENTION: Aucun poids de modele trouve!")
        print("L'application fonctionnera mais les predictions ne seront pas precises.")
        print("\nPour configurer les modeles:")
        print("  python -m models.download_models --setup")
        print("\nOu telechargez des poids pre-entraines depuis:")
        print("  - https://github.com/Tai-Hsien/MeshSegNet")
        print("  - https://github.com/limhoyeon/ToothGroupNetwork")
        print("  - https://github.com/Hamagistral/TeethSeg")
        return False

    return True


def main():
    """Main entry point."""
    print("=" * 50)
    print("  SEGMENTATION DE COURONNES DENTAIRES")
    print("  Powered by MeshSegNet AI")
    print("=" * 50)

    # Check dependencies
    if not check_dependencies():
        sys.exit(1)

    # Check models (warning only)
    check_models()

    # Create output directories
    output_dir = project_root / 'output'
    (output_dir / 'Maxillaire').mkdir(parents=True, exist_ok=True)
    (output_dir / 'Mandibulaire').mkdir(parents=True, exist_ok=True)

    print("\nDemarrage de l'interface graphique...")

    # Import and run GUI
    from gui.main_window import main as run_gui
    run_gui()


if __name__ == '__main__':
    main()
