# Ilaria RVC 3.0.0

The full Windows ZIP is for NVIDIA GPUs and includes Python 3.10, PyTorch 2.10, and CUDA 12.8.

## Getting started

1. [Download the full Windows ZIP](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/3.0.0/ILARIA_RVC-3.0.0.zip?download=true) and extract it to a new folder.
2. Run `Ilaria RVC.exe` for the desktop app. For the Web UI, open `app/ILARIA_RVC.bat` or `app/ILARIA_RVC_LOGS.bat` to show the console.
3. Import voice models from **Models** in the desktop app or from the Web UI, or place each model's `.pth` and matching `.index` files in its own subfolder under `models/`.

| Folder | Contents |
| --- | --- |
| `models/` | Voice models and retrieval indexes |
| `app/` | Application, runtime, configuration, and audio assets |
| `app/datasets/` | Audio for training |
| `app/logs/` | Prepared training data, logs, and checkpoints |
| `docs/` | Changelog, feature overview, and upstream documentation |
| `notebooks/` | Kaggle, Google Colab, and Lightning AI Studio notebooks |

## Upgrading to 3.0.0

1. Close your current installation and extract the [full 3.0.0 Windows ZIP](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/3.0.0/ILARIA_RVC-3.0.0.zip?download=true) into a new folder.
2. Copy your model folders into `models/`, keeping each `.pth` and its matching `.index` together. If you want to carry over datasets and training checkpoints, copy their folders into `app/datasets/` and `app/logs/` respectively.
3. Launch `Ilaria RVC.exe` from the new folder. Keep your previous installation as a backup until you have checked your models and training data.

[Download the Windows ZIP](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/3.0.0/ILARIA_RVC-3.0.0.zip?download=true) · [Changelog](docs/CHANGELOG.md) · [License](LICENSE.md) · [Contributing](CONTRIBUTING.md) · [Upstream license](docs/upstream/LICENSE) · [Third-party notices](docs/upstream/THIRD-PARTY-NOTICES.txt)
