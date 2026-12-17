# SurfaceIQ deployment guide

## Recommended setup

- **Frontend:** Vercel (Next.js).
- **Backend:** Railway (FastAPI + PyTorch, Docker deployment).
- **Database:** start with SQLite on a Railway persistent volume; use managed PostgreSQL for a more durable multi-instance deployment.

The model checkpoint and `outputs/ood_detector.json` must be present in the backend image. The NEU dataset is not needed at inference time.

## 1. Prepare the repository

Commit the source code and model artifacts. Do not commit `.venv`, `node_modules`, caches, or the full raw dataset. Keep `models/defect_resnet18.pth` and `outputs/ood_detector.json` available to the backend build. The checkpoint is about 45 MB and is below GitHub's 100 MB single-file limit; check the OOD JSON size too.

Add a `.gitignore` that excludes:
- `.venv/`, `venv/`, `__pycache__/`, `.pytest_cache/`
- `frontend/node_modules/`, `frontend/.next/`
- `*.db`, `*.sqlite`, `.env`
- raw/split dataset folders if you do not have redistribution rights

If you exclude `dataset/`, the deployed API still works: inference loads the checkpoint and OOD artifact, not the training images.

## 2. Deploy the backend to Railway

1. Push the repository to GitHub.
2. In Railway, create a new project and deploy from the GitHub repository.
3. Set the service root to the repository root and use the included `Dockerfile`.
4. Add a persistent volume mounted at `/data`.
5. Set these variables:

```env
PORT=8000
DATABASE_URL=sqlite:////data/surfaceiq.db
CORS_ORIGINS=https://YOUR-FRONTEND.vercel.app
```

Railway usually injects `PORT`; the Docker command below binds to it. If Railway provides a managed PostgreSQL database, set `DATABASE_URL` to its connection URL instead and omit the SQLite volume requirement.

6. After deployment, open `https://YOUR-BACKEND.up.railway.app/health`. Expect `status: ok` and `model_loaded: false` until the first prediction loads the model. Then test `/docs` and upload an image through `POST /api/v1/predict`.

**Resource note:** PyTorch is a large dependency. Use a service plan with enough RAM for loading the model and handling inference; a tiny/free instance may run out of memory or sleep. Start with one backend replica when using SQLite.

## 3. Deploy the frontend to Vercel

1. Import the same GitHub repository into Vercel.
2. Set **Root Directory** to `frontend`.
3. Add this environment variable:

```env
NEXT_PUBLIC_API_URL=https://YOUR-BACKEND.up.railway.app
```

4. Deploy. The variable is embedded at build time, so redeploy after changing it.
5. Add the final Vercel domain to the backend's `CORS_ORIGINS` variable, then redeploy/restart the backend.

## 4. Production smoke test

- Visit the Vercel URL.
- Confirm the API status indicator is online.
- Upload one NEU test image and check the predicted class.
- Upload the previously tested unrelated image and confirm the OOD guardrail rejects it.
- Refresh history and confirm the inspection persists after a backend restart (this checks the persistent volume/database).

## 5. Before sharing publicly

- Do not expose secrets or database credentials in GitHub.
- Add rate limiting and authentication if the endpoint will be public.
- Restrict upload size and file types (already enforced by the API).
- Consider managed PostgreSQL before scaling beyond one backend instance.
- Monitor memory and cold-start latency.
- State clearly in the portfolio that this is a benchmark-trained prototype, not a certified industrial inspection system.
