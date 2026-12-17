# SurfaceIQ — Steel Surface Defect Inspection

SurfaceIQ is an applied computer-vision prototype that classifies steel-surface images into six NEU-CLS defect categories. It combines a PyTorch/torchvision ResNet18 classifier, a FastAPI inference service, SQLite inspection history, and a Next.js dashboard.

> **Scope:** research/portfolio prototype. It predicts one class for the whole image; it is not a validated production inspection system. Its OOD detector is a guardrail, not a guarantee, and cross-factory generalisation has not been established.

## What it does

- Accepts BMP, PNG, JPEG and TIFF images (maximum 10 MB).
- Resizes and converts images to grayscale, then applies ImageNet normalization.
- Runs ResNet18 inference for six NEU-CLS classes:
  `crazing`, `inclusion`, `patches`, `pitted_surface`, `rolled-in_scale`, `scratches`.
- Returns the predicted class, confidence and class scores.
- When `outputs/ood_detector.json` is present, compares the ResNet18 feature embedding with the NEU training distribution using a Mahalanobis-distance detector and can reject unfamiliar inputs as `uncertain`.
- Stores inspection metadata and predictions in a SQL database.
- Provides a Next.js dashboard for upload, results and inspection history.

## Architecture

```mermaid
flowchart TD
    A[Image upload] --> B[Next.js dashboard]
    B -->|multipart/form-data| C[FastAPI API]
    C --> D[Image validation and preprocessing]
    D --> E[ResNet18 classifier]
    E --> F[Six-class scores]
    E --> G[Feature embedding]
    G --> H[Mahalanobis OOD detector]
    F --> I{Accepted?}
    H --> I
    I -->|Yes| J[Defect prediction]
    I -->|No| K[Uncertain / unsupported]
    J --> L[(Inspection database)]
    K --> L
    L --> C
```

## Repository layout

```text
backend/       FastAPI routes, database connection and ORM model
frontend/      Next.js + TypeScript dashboard
ml/            Dataset, model, training, inference and OOD code
models/        Trained ResNet18 checkpoint
outputs/       Calibration and OOD detector artifacts
dataset/       NEU-CLS dataset and deterministic splits (not required at inference)
```

## Run locally (Windows PowerShell)

Use Python 3.10+ and Node.js 18+.

### Backend

Activate your existing virtual environment, from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
pip install -r requirements-api.txt
python -m uvicorn backend.main:app --reload
```

API docs: http://127.0.0.1:8000/docs  
Health check: http://127.0.0.1:8000/health

### Frontend

In a second terminal:

```powershell
cd frontend
npm install
$env:NEXT_PUBLIC_API_URL="http://localhost:8000"
npm run dev
```

Dashboard: http://localhost:3000

## Model training (optional)

The deployed application uses the checkpoint in `models/defect_resnet18.pth`; you do not need the dataset to run inference.

To reproduce training, install `requirements-ml.txt`, prepare the splits using the project scripts, and run the training entry point appropriate to the checked-out version. Do not overwrite the baseline checkpoint without comparing the candidate on a held-out test set and external images.

## API

- `GET /health` — service and model status.
- `POST /api/v1/predict` — multipart upload using form field `file`.
- `GET /api/v1/inspections?limit=50` — recent inspection records (limit is capped).

## Model and evaluation notes

- Backbone: ResNet18 with six output classes.
- Dataset: NEU-CLS.
- Preprocessing: grayscale, 224×224 resize, ImageNet normalization.
- OOD guardrail: class-conditional feature-space Mahalanobis distance, calibrated on NEU validation embeddings.
- Reported NEU held-out classification result from the project work: 269/270 correct (99.63%). This is dataset-specific and should not be interpreted as real-world factory performance.
- The OOD guardrail is not a substitute for external-domain validation. A high OOD acceptance rate on NEU does not prove good detection of every unfamiliar input.

## Deployment

See [DEPLOYMENT.md](DEPLOYMENT.md). Recommended split: Next.js on Vercel; FastAPI/PyTorch on Railway with a persistent volume for SQLite, or managed PostgreSQL.

## Limitations

- Six known classes only; no object localisation or segmentation.
- NEU-CLS images are controlled benchmark data; real factory lighting, cameras, materials and surface conditions can differ.
- OOD rejection can produce false accepts and false rejects.
- Database records image filename and prediction metadata; uploaded image files are not retained by this API.
- This prototype must not be used as the sole basis for industrial quality or safety decisions.
