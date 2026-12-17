# SurfaceIQ — next steps

## What changed
- The original `models/defect_resnet18.pth` baseline is preserved.
- `ml/calibrate_rejection.py` calibrates a low-confidence rejection threshold from the NEU validation split.
- `ml/inference.py` returns `accepted=false` and labels an image `uncertain` when its top score falls below that threshold.
- The dashboard displays an uncertainty warning rather than presenting a low-score class as a reliable answer.
- `ml/data.py` includes conservative brightness/contrast, blur and autocontrast variation for a separate candidate training experiment.
- `ml/train_candidate.py` fine-tunes a separate `defect_resnet18_domain_candidate.pth`; it never overwrites the baseline.

## Run the current app
From the project root, activate your existing virtual environment, then:

Terminal 1:
```powershell
python -m uvicorn backend.main:app --reload
```

Terminal 2:
```powershell
cd frontend
npm run dev
```
Open http://localhost:3000.

## Recalibrate the rejection guardrail
Run from the project root:
```powershell
python -m ml.calibrate_rejection
```
This writes `outputs/rejection_threshold.json`.

## Train a separate candidate (optional; takes time)
Run from the project root:
```powershell
python -m ml.train_candidate --epochs 8 --batch-size 16
```
The script writes `models/defect_resnet18_domain_candidate.pth` and `outputs/domain_candidate_report.json`.
It evaluates on the existing fixed NEU test split. Do not promote the candidate merely because it trains; compare its test metrics with the baseline and evaluate on a separately labelled external dataset.

## Verified baseline results in this environment
- Existing fixed NEU test split: 269/270 correct (99.63%).
- Validation-calibrated rejection threshold: 0.984976.
- On the same NEU test split, the guardrail rejected 15/270 (5.56%); the remaining 255 were 255/255 correct.
- This does **not** establish external-dataset accuracy. The threshold only catches low-confidence unfamiliar inputs; high-confidence out-of-distribution inputs can still be wrong.

## Important
The candidate training run was not completed in this environment, so no candidate checkpoint is included and the baseline remains the production model. External dataset evaluation is still outstanding. This is a guardrail and a reproducible next experiment, not a claim that domain shift has been solved.
