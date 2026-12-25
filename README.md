# Ilaria RVC 3.1.0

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

## Updating to 3.1.0

In System & Updates > Updates & App, choose Check for Updates, then Download & Restart. From 3.0.2, install 3.0.2.1 first and repeat after restart for 3.1.0. Earlier 3.0.x installations may need additional checks. This patch keeps your existing runtime. The first 22k run downloads missing weights and verifies them before use.

Select **22k** in Training for [Redpanda VC](app/redpanda22/UPSTREAM.txt) with ContentVec and Legacy Core 3. For source installations, install the [profile dependencies](app/redpanda22/requirements.txt) into app/assets/redpanda22/packages using the app Python and pip --no-deps --target.

## Installing the 3.0.0 base from an older layout

1. Close your current installation and extract the [full 3.0.0 Windows ZIP](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/3.0.0/ILARIA_RVC-3.0.0.zip?download=true) into a new folder.
2. Copy your model folders into `models/`, keeping each `.pth` and its matching `.index` together. If you want to carry over datasets and training checkpoints, copy their folders into `app/datasets/` and `app/logs/` respectively.
3. Launch `Ilaria RVC.exe` from the new folder. Keep your previous installation as a backup until you have checked your models and training data.

[Download the Windows ZIP](https://huggingface.co/TheStinger/Ilaria_RVC/resolve/main/releases/3.0.0/ILARIA_RVC-3.0.0.zip?download=true) · [Changelog](docs/CHANGELOG.md) · [License](LICENSE.md) · [Contributing](CONTRIBUTING.md) · [Upstream license](docs/upstream/LICENSE) · [Third-party notices](docs/upstream/THIRD-PARTY-NOTICES.txt)
