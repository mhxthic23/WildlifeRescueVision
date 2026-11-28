# Wildlife Rescue Vision

Wildlife Rescue Vision is a Streamlit application for Indonesian wildlife detection. It compares a fine-tuned YOLO11n wildlife model with the COCO baseline and provides an image enhancement workflow using OpenCV.

## Runtime files

- `app.py`: Streamlit application entry point.
- `config.py`: model paths and inference/enhancement defaults.
- `src/`: image preprocessing, enhancement, and detection pipeline.
- `models/best.pt`: fine-tuned 44-class wildlife model.
- `models/yolo11n.pt`: COCO baseline model.
- `assets/forest_background.jpg`: application background.
- `requirements.txt`: pinned Python dependencies, including CPU-only PyTorch wheels for cloud deployment.

Research datasets, evaluation outputs, training scripts, notebooks, and milestone reports are not required to run the application and are excluded from Git.

## Run locally

Use Python 3.13 or a compatible environment, then install the project dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
streamlit run app.py
```

The UI accepts an uploaded image or camera capture, applies the configurable enhancement stages, and displays detection results from both models.

## Tests

Run the unit tests with:

```powershell
python -m unittest discover tests -v
```

Tests use generated sample images and do not require the research dataset.

## Streamlit Community Cloud

Deploy this repository using branch `main` and root-level entry point `app.py`. See [docs/DEPLOYMENT_READINESS.md](docs/DEPLOYMENT_READINESS.md) for deployment settings, model sizes, and the repository inclusion policy.
