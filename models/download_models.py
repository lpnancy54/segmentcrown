"""
Script to download pretrained models for dental segmentation.

Available models:
1. MeshSegNet - Original model from Tai-Hsien/MeshSegNet
2. iMeshSegNet - Improved version with attention mechanism
3. ToothGroupNetwork - MICCAI 2022 challenge winner

Sources:
- https://github.com/Tai-Hsien/MeshSegNet
- https://github.com/limhoyeon/ToothGroupNetwork
- https://github.com/Hamagistral/TeethSeg
"""

import os
import sys
import hashlib
import urllib.request
from pathlib import Path
from typing import Optional, Dict

# Model URLs and checksums
# Note: These are placeholder URLs - actual pretrained weights need to be obtained
# from the original repositories or trained on dental datasets

MODELS_INFO = {
    'meshsegnet_upper': {
        'url': None,  # No public weights available
        'filename': 'meshsegnet_upper.pth',
        'description': 'MeshSegNet for upper jaw (maxillaire)',
        'source': 'https://github.com/Tai-Hsien/MeshSegNet'
    },
    'meshsegnet_lower': {
        'url': None,
        'filename': 'meshsegnet_lower.pth',
        'description': 'MeshSegNet for lower jaw (mandibulaire)',
        'source': 'https://github.com/Tai-Hsien/MeshSegNet'
    },
    'imeshsegnet_upper': {
        'url': None,
        'filename': 'imeshsegnet_upper.pth',
        'description': 'iMeshSegNet for upper jaw (improved)',
        'source': 'https://github.com/Tai-Hsien/MeshSegNet'
    },
    'imeshsegnet_lower': {
        'url': None,
        'filename': 'imeshsegnet_lower.pth',
        'description': 'iMeshSegNet for lower jaw (improved)',
        'source': 'https://github.com/Tai-Hsien/MeshSegNet'
    },
    'toothgroupnet': {
        'url': None,
        'filename': 'toothgroupnet.pth',
        'description': 'ToothGroupNetwork - MICCAI 2022 winner',
        'source': 'https://github.com/limhoyeon/ToothGroupNetwork'
    }
}

# Alternative: HuggingFace models that might have weights
HUGGINGFACE_MODELS = {
    'teethseg': {
        'repo': 'Hamagistral/TeethSeg',
        'description': 'MeshSegNet trained on 3DTeethSeg challenge data'
    }
}


def get_models_dir() -> Path:
    """Get the models directory path."""
    return Path(__file__).parent / 'weights'


def download_file(url: str, destination: Path, show_progress: bool = True) -> bool:
    """
    Download a file with progress indication.

    Args:
        url: URL to download from
        destination: Local path to save file
        show_progress: Show download progress

    Returns:
        True if successful
    """
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)

        if show_progress:
            print(f"Telechargement: {url}")
            print(f"Destination: {destination}")

        def reporthook(block_num, block_size, total_size):
            if show_progress and total_size > 0:
                downloaded = block_num * block_size
                percent = min(100, downloaded * 100 / total_size)
                sys.stdout.write(f"\rProgres: {percent:.1f}%")
                sys.stdout.flush()

        urllib.request.urlretrieve(url, str(destination), reporthook)

        if show_progress:
            print("\nTermine!")

        return True

    except Exception as e:
        print(f"Erreur de telechargement: {e}")
        return False


def download_from_huggingface(repo_id: str, filename: str, destination: Path) -> bool:
    """
    Download model from HuggingFace Hub.

    Args:
        repo_id: HuggingFace repository ID
        filename: Name of the file to download
        destination: Local path to save file

    Returns:
        True if successful
    """
    try:
        from huggingface_hub import hf_hub_download

        downloaded_path = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=destination.parent,
            local_dir_use_symlinks=False
        )

        print(f"Modele telecharge: {downloaded_path}")
        return True

    except ImportError:
        print("huggingface_hub n'est pas installe.")
        print("Installez avec: pip install huggingface_hub")
        return False
    except Exception as e:
        print(f"Erreur HuggingFace: {e}")
        return False


def create_dummy_weights(model_name: str, destination: Path) -> bool:
    """
    Create dummy weights for testing (model will need training).

    Args:
        model_name: Name of the model
        destination: Path to save weights

    Returns:
        True if successful
    """
    import torch
    from models.meshsegnet import MeshSegNet, iMeshSegNet

    destination.parent.mkdir(parents=True, exist_ok=True)

    if 'imeshsegnet' in model_name:
        model = iMeshSegNet(num_classes=15, num_features=15)
    else:
        model = MeshSegNet(num_classes=15, num_features=15)

    torch.save(model.state_dict(), str(destination))
    print(f"Poids initialises sauvegardes: {destination}")
    print("ATTENTION: Ces poids ne sont pas entraines!")
    print("Le modele necessita un entrainement sur des donnees dentaires annotees.")

    return True


def list_available_models():
    """List all available models and their status."""
    models_dir = get_models_dir()

    print("\n" + "=" * 60)
    print("MODELES DE SEGMENTATION DENTAIRE DISPONIBLES")
    print("=" * 60)

    for name, info in MODELS_INFO.items():
        weight_path = models_dir / info['filename']
        status = "Installe" if weight_path.exists() else "Non installe"

        print(f"\n{name}:")
        print(f"  Description: {info['description']}")
        print(f"  Source: {info['source']}")
        print(f"  Status: {status}")
        if info['url']:
            print(f"  URL: {info['url']}")

    print("\n" + "=" * 60)
    print("MODELES HUGGINGFACE")
    print("=" * 60)

    for name, info in HUGGINGFACE_MODELS.items():
        print(f"\n{name}:")
        print(f"  Repository: {info['repo']}")
        print(f"  Description: {info['description']}")

    print()


def setup_models(create_dummy: bool = True):
    """
    Setup models for the application.

    Args:
        create_dummy: Create dummy weights if no pretrained available
    """
    models_dir = get_models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)

    print("\nConfiguration des modeles de segmentation dentaire...")
    print(f"Repertoire des modeles: {models_dir}")

    # Try to download available models
    for name, info in MODELS_INFO.items():
        weight_path = models_dir / info['filename']

        if weight_path.exists():
            print(f"\n{name}: Deja installe")
            continue

        if info['url']:
            print(f"\nTelechargement de {name}...")
            if download_file(info['url'], weight_path):
                continue

        if create_dummy:
            print(f"\nCreation de poids initiaux pour {name}...")
            create_dummy_weights(name, weight_path)

    print("\nConfiguration terminee!")
    print("\nPour utiliser des modeles pre-entraines:")
    print("1. Telechargez les poids depuis les sources listees ci-dessus")
    print("2. Placez-les dans:", models_dir)
    print("3. Ou entrainez vos propres modeles avec des donnees annotees")
    print("\nDatasets recommandes:")
    print("- 3DTeethSeg Challenge: https://github.com/abenhamadou/3DTeethSeg22_challenge")
    print("- Teeth3DS Dataset (demande d'acces necessaire)")


def download_3dteethseg_model():
    """
    Try to download the TeethSeg model from HuggingFace.
    """
    print("\nTentative de telechargement du modele TeethSeg...")

    try:
        from huggingface_hub import hf_hub_download, list_repo_files

        # List available files in the repo
        repo_id = "Hamagistral/TeethSeg"

        try:
            files = list_repo_files(repo_id)
            print(f"Fichiers disponibles dans {repo_id}:")
            for f in files:
                print(f"  - {f}")

            # Download model files
            models_dir = get_models_dir()
            for f in files:
                if f.endswith('.pth') or f.endswith('.pt'):
                    print(f"\nTelechargement de {f}...")
                    hf_hub_download(
                        repo_id=repo_id,
                        filename=f,
                        local_dir=models_dir,
                        local_dir_use_symlinks=False
                    )
                    print(f"Telecharge: {models_dir / f}")

        except Exception as e:
            print(f"Impossible d'acceder au repo: {e}")

    except ImportError:
        print("Installez huggingface_hub: pip install huggingface_hub")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Gestion des modeles de segmentation dentaire')
    parser.add_argument('--list', action='store_true', help='Lister les modeles disponibles')
    parser.add_argument('--setup', action='store_true', help='Configurer les modeles')
    parser.add_argument('--download-hf', action='store_true', help='Telecharger depuis HuggingFace')
    parser.add_argument('--create-dummy', action='store_true', help='Creer des poids non entraines')

    args = parser.parse_args()

    if args.list:
        list_available_models()
    elif args.download_hf:
        download_3dteethseg_model()
    elif args.setup or args.create_dummy:
        setup_models(create_dummy=True)
    else:
        parser.print_help()
        print("\n" + "-" * 40)
        list_available_models()
