
"""Feature-space OOD detector for SurfaceIQ.

Fits class-conditional Gaussian prototypes on the NEU training embeddings and
calibrates a distance cutoff on the NEU validation split. This is distinct from
softmax confidence: it measures whether an image's learned representation is
near the training distribution.
"""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from .config import CLASSES, MODEL_DIR, OUTPUT_DIR
from .data import NEUDataset
from .model import build_model

def make_model(device):
    ckpt = torch.load(MODEL_DIR / "defect_resnet18.pth", map_location=device, weights_only=False)
    model = build_model(len(ckpt["classes"]), False).to(device).eval()
    model.load_state_dict(ckpt["state_dict"])
    return model

@torch.inference_mode()
def embeddings(model, split, device, batch_size=32):
    ds = NEUDataset(split, training=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    rows, labels = [], []
    captured = []
    hook = model.avgpool.register_forward_hook(
        lambda module, inputs, output: captured.append(torch.flatten(output, 1).detach().cpu().numpy())
    )
    try:
        for x, y in loader:
            captured.clear()
            model(x.to(device))
            rows.append(captured[-1])
            labels.extend(y.numpy().tolist())
    finally:
        hook.remove()
    return np.concatenate(rows), np.asarray(labels)

def fit_detector(train_z, train_y, val_z, val_y, classes, quantile=0.99):
    # Shrinkage covariance stabilises estimates with a small dataset.
    global_mean = train_z.mean(axis=0)
    centered = train_z - global_mean
    cov = centered.T @ centered / max(len(centered) - len(classes), 1)
    # Diagonal shrinkage + ridge makes inversion stable.
    diagonal = np.diag(np.diag(cov))
    cov = 0.8 * cov + 0.2 * diagonal + np.eye(cov.shape[0]) * 1e-4
    precision = np.linalg.pinv(cov).astype(np.float32)
    means = np.stack([train_z[train_y == i].mean(axis=0) for i in range(len(classes))]).astype(np.float32)

    def distances(z):
        delta = z[:, None, :] - means[None, :, :]
        d2 = np.einsum("ncd,de,nce->nc", delta, precision, delta, optimize=True)
        return np.sqrt(np.maximum(d2.min(axis=1), 0))

    val_d = distances(val_z)
    threshold = float(np.quantile(val_d, quantile))
    return {"means": means.tolist(), "precision": precision.tolist(),
            "threshold": threshold, "quantile": quantile,
            "validation_distance_quantile": threshold,
            "validation_acceptance": float((val_d <= threshold).mean()),
            "class_names": classes}

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(device)
    tr_z, tr_y = embeddings(model, "train", device)
    va_z, va_y = embeddings(model, "val", device)
    te_z, te_y = embeddings(model, "test", device)
    detector = fit_detector(tr_z, tr_y, va_z, va_y, CLASSES)
    means = np.asarray(detector["means"], dtype=np.float32)
    precision = np.asarray(detector["precision"], dtype=np.float32)
    def dist(z):
        delta = z[:, None, :] - means[None, :, :]
        return np.sqrt(np.maximum(np.einsum("ncd,de,nce->nc", delta, precision, delta, optimize=True).min(1), 0))
    test_d = dist(te_z)
    detector["test_known_acceptance"] = float((test_d <= detector["threshold"]).mean())
    detector["test_known_rejection"] = float((test_d > detector["threshold"]).mean())
    detector["test_samples"] = int(len(te_y))
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = OUTPUT_DIR / "ood_detector.json"
    path.write_text(json.dumps(detector), encoding="utf-8")
    print(json.dumps({k:v for k,v in detector.items() if k not in ("means","precision")}, indent=2))
    print("Saved:", path)

if __name__ == "__main__":
    main()
