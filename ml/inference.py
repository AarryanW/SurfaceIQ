from pathlib import Path
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from .config import CLASSES, MODEL_DIR, IMAGE_SIZE
from .model import build_model
import json
import numpy as np

class Predictor:
    def __init__(self,path=MODEL_DIR/"defect_resnet18.pth"):
        if not Path(path).exists(): raise FileNotFoundError(f"Model not found at {path}; train first.")
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt=torch.load(path,map_location=self.device,weights_only=False)
        self.classes=ckpt["classes"]; self.model=build_model(len(self.classes),False)
        self.model.load_state_dict(ckpt["state_dict"]); self.model.to(self.device).eval()
        threshold_path = Path(__file__).resolve().parents[1] / "outputs" / "rejection_threshold.json"
        self.rejection_threshold = 0.0
        if threshold_path.exists():
            self.rejection_threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"])
        self.ood = None
        ood_path = Path(__file__).resolve().parents[1] / "outputs" / "ood_detector.json"
        if ood_path.exists():
            self.ood = json.loads(ood_path.read_text(encoding="utf-8"))
            self.ood_means = torch.tensor(self.ood["means"], dtype=torch.float32, device=self.device)
            self.ood_precision = torch.tensor(self.ood["precision"], dtype=torch.float32, device=self.device)
        self.transform=transforms.Compose([transforms.Resize((IMAGE_SIZE,IMAGE_SIZE)),
            transforms.Grayscale(num_output_channels=3),transforms.ToTensor(),
            transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    @torch.inference_mode()
    def predict(self,image):
        x=self.transform(image.convert("L")).unsqueeze(0).to(self.device)
        captured = []
        hook = self.model.avgpool.register_forward_hook(
            lambda module, inputs, output: captured.append(torch.flatten(output, 1).detach())
        )
        try:
            logits = self.model(x)
        finally:
            hook.remove()
        probs=F.softmax(logits,dim=1)[0]; score,index=probs.max(0)
        softmax_ok = float(score.item()) >= self.rejection_threshold
        ood_distance = None
        ood_ok = True
        if self.ood is not None and captured:
            z = captured[-1]
            delta = z[:, None, :] - self.ood_means[None, :, :]
            d2 = torch.einsum("ncd,de,nce->nc", delta, self.ood_precision, delta)
            ood_distance = float(torch.sqrt(torch.clamp(d2.min(dim=1).values, min=0)).item())
            ood_ok = ood_distance <= float(self.ood["threshold"])
        accepted = softmax_ok and ood_ok
        reason = "accepted"
        if not ood_ok: reason = "outside_neu_feature_distribution"
        elif not softmax_ok: reason = "low_softmax_confidence"
        return {"predicted_class":self.classes[index.item()] if accepted else "uncertain", "raw_predicted_class":self.classes[index.item()],
                "confidence":round(score.item(),6), "accepted":accepted,
                "rejection_reason":reason, "ood_distance":None if ood_distance is None else round(ood_distance,6),
                "ood_threshold":None if self.ood is None else round(float(self.ood["threshold"]),6),
                "rejection_threshold":round(self.rejection_threshold,6),
                "probabilities":{c:round(probs[i].item(),6) for i,c in enumerate(self.classes)},
                "device":str(self.device),
                "note":"When calibrated, the feature-space detector rejects inputs whose ResNet18 embeddings are far from the NEU training distribution. OOD detection is imperfect and must be evaluated on representative external images."}
