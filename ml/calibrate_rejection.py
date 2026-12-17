"""Calibrate a conservative low-confidence rejection threshold on validation data."""
import json
import numpy as np
import torch
from torch.utils.data import DataLoader
from .config import CLASSES, MODEL_DIR, OUTPUT_DIR
from .data import NEUDataset
from .model import build_model

def main():
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ck=torch.load(MODEL_DIR/'defect_resnet18.pth',map_location=device,weights_only=False)
    model=build_model(len(ck['classes']),False).to(device); model.load_state_dict(ck['state_dict']); model.eval()
    loader=DataLoader(NEUDataset('val'),batch_size=32)
    scores=[]
    with torch.inference_mode():
        for x,_ in loader: scores.extend(torch.softmax(model(x.to(device)),1).max(1).values.cpu().tolist())
    threshold=float(np.quantile(scores,0.05))
    OUTPUT_DIR.mkdir(exist_ok=True)
    out={'model':'defect_resnet18.pth','method':'5th percentile of maximum softmax scores on NEU validation split','threshold':threshold,'validation_samples':len(scores),'expected_validation_reject_rate_approx':0.05,'warning':'This only rejects low-confidence inputs. It is not a reliable detector for every out-of-distribution image; high-confidence unknowns can still pass.'}
    (OUTPUT_DIR/'rejection_threshold.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
