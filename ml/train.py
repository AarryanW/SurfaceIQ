import argparse, json, random, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from .config import CLASSES, MODEL_DIR, OUTPUT_DIR, SEED
from .data import NEUDataset
from .model import build_model

def epoch(model,loader,loss_fn,optimizer,device,training):
    model.train(training); losses=0.; pred=[]; truth=[]
    with (torch.enable_grad() if training else torch.no_grad()):
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=loss_fn(logits,y)
            if training: loss.backward(); optimizer.step()
            losses += loss.item()*len(y); pred.extend(logits.argmax(1).cpu().tolist()); truth.extend(y.cpu().tolist())
    return losses/len(loader.dataset),accuracy_score(truth,pred)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--epochs",type=int,default=12); p.add_argument("--batch-size",type=int,default=16)
    p.add_argument("--lr",type=float,default=1e-4); p.add_argument("--workers",type=int,default=0)
    p.add_argument("--no-pretrained",action="store_true"); a=p.parse_args()
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Training device:",device)
    if device.type=="cuda": print("GPU:",torch.cuda.get_device_name(0))
    train=DataLoader(NEUDataset("train",True),batch_size=a.batch_size,shuffle=True,num_workers=a.workers)
    val=DataLoader(NEUDataset("val"),batch_size=a.batch_size,num_workers=a.workers)
    test=DataLoader(NEUDataset("test"),batch_size=a.batch_size,num_workers=a.workers)
    model=build_model(len(CLASSES),not a.no_pretrained).to(device)
    loss_fn=nn.CrossEntropyLoss(); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4)
    MODEL_DIR.mkdir(exist_ok=True); OUTPUT_DIR.mkdir(exist_ok=True)
    best=-1.; history=[]
    for e in range(1,a.epochs+1):
        t=time.time(); tl,ta=epoch(model,train,loss_fn,opt,device,True); vl,va=epoch(model,val,loss_fn,None,device,False)
        history.append({"epoch":e,"train_loss":tl,"train_accuracy":ta,"val_loss":vl,"val_accuracy":va})
        print(f"Epoch {e}/{a.epochs}: train loss={tl:.4f} acc={ta:.3f}; val loss={vl:.4f} acc={va:.3f}; {time.time()-t:.1f}s")
        if va>best:
            best=va
            torch.save({"state_dict":model.state_dict(),"classes":CLASSES,"best_val_accuracy":best},MODEL_DIR/"defect_resnet18.pth")
    ckpt=torch.load(MODEL_DIR/"defect_resnet18.pth",map_location=device,weights_only=False); model.load_state_dict(ckpt["state_dict"]); model.eval()
    pred=[]; truth=[]
    with torch.no_grad():
        for x,y in test:
            pred += model(x.to(device)).argmax(1).cpu().tolist(); truth += y.tolist()
    report={"device":str(device),"best_validation_accuracy":best,"test_accuracy":accuracy_score(truth,pred),
            "classification_report":classification_report(truth,pred,target_names=CLASSES,output_dict=True,zero_division=0),
            "confusion_matrix":confusion_matrix(truth,pred).tolist(),"history":history}
    (OUTPUT_DIR/"training_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print("Held-out test accuracy:",round(report["test_accuracy"],4))
    print("Saved checkpoint:",MODEL_DIR/"defect_resnet18.pth")
if __name__=="__main__": main()
