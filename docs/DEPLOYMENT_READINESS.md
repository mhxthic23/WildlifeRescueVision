# Streamlit Community Cloud deployment readiness

## Deployment settings

- Repository: <https://github.com/mhxthic23/WildlifeRescueVision>
- Branch: `main`
- Main file: `app.py` (repository root)
- Dependencies: `requirements.txt`
- Python: 3.13, matching the project environment and pinned dependencies
- `packages.txt`: not required; the application uses Python wheels and does not need additional system packages.
- `.streamlit/config.toml`: not required; the app sets its page configuration in `app.py` and uses its existing UI settings.

In Streamlit Community Cloud, create an app from this repository, select branch `main`, and set the main file path to `app.py`.

## Runtime model files

The UI uses both checkpoints for the wildlife and baseline comparison:

| File | Approximate size | Purpose |
|---|---:|---|
| `models/best.pt` | 5.27 MiB | Fine-tuned Indonesian wildlife model (44 classes) |
| `models/yolo11n.pt` | 5.35 MiB | COCO baseline model |

Both files are below GitHub's 100 MiB per-file limit and are explicitly allowed by `.gitignore`. Git LFS is not needed.

## Upload and secret exclusions

The ignore rules retain local files while excluding them from Git:

- `.venv/`, other virtual environments, Python/test caches, notebook checkpoints, and temporary files.
- `datasets/raw/`, `datasets/processed/`, and ZIP archives.
- `outputs/` and `M5_Project_Sync/`, including generated training and evaluation artifacts.
- `.env*`, Streamlit secrets, credential files, and private-key files.
- Local `.kilo/` and `.vscode/` settings.

The UI background at `assets/forest_background.jpg` is retained. Research datasets and reference mockups are not tracked; the application does not need them at runtime. Ignore rules only affect Git and do not delete local files.

## Dependency and verification notes

`requirements.txt` pins the versions used by the project and includes the PyTorch CPU wheel index so Linux deployment resolves the CPU-only `torch` and `torchvision` packages. No credentials or secrets are required by the app.

Before deploying, run:

```powershell
python -m compileall -q app.py config.py src tests
python -m unittest discover tests -v
```

In the Cloud setup, use the repository's `main` branch and root-level `app.py`. The app's file upload and inference features do not require access to the research datasets.
