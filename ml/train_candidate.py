"""Fine-tune a separate candidate with mild acquisition/domain variation.
Never overwrites the production baseline checkpoint."""
import argparse, json, random, time
from pathlib import Path
import numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from .config import CLASSES, MODEL_DIR, OUTPUT_DIR, SEED
from .data import NEUDataset
from .model import build_model

BASELINE = MODEL_DIR / 'defect_resnet18.pth'
CANDIDATE = MODEL_DIR / 'defect_resnet18_domain_candidate.pth'

def run_epoch(model, loader, criterion, optimizer, device):
    training = optimizer is not None
    model.train(training); total_loss=0.; preds=[]; labels=[]
    context=torch.enable_grad() if training else torch.no_grad()
    with context:
        for x,y in loader:
            x,y=x.to(device),y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits=model(x); loss=criterion(logits,y)
            if training: loss.backward(); optimizer.step()
            total_loss += loss.item()*len(y)
            preds.extend(logits.argmax(1).cpu().tolist()); labels.extend(y.cpu().tolist())
    return total_loss/len(loader.dataset), accuracy_score(labels,preds), preds, labels

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--epochs',type=int,default=8); ap.add_argument('--batch-size',type=int,default=16); ap.add_argument('--lr',type=float,default=2e-5); ap.add_argument('--workers',type=int,default=0); args=ap.parse_args()
    if not BASELINE.exists(): raise FileNotFoundError(f'Baseline checkpoint missing: {BASELINE}')
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train=DataLoader(NEUDataset('train',True),batch_size=args.batch_size,shuffle=True,num_workers=args.workers)
    val=DataLoader(NEUDataset('val'),batch_size=args.batch_size,num_workers=args.workers)
    test=DataLoader(NEUDataset('test'),batch_size=args.batch_size,num_workers=args.workers)
    model=build_model(len(CLASSES),False).to(device)
    base=torch.load(BASELINE,map_location=device,weights_only=False); model.load_state_dict(base['state_dict'])
    opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4); criterion=nn.CrossEntropyLoss()
    best=-1; history=[]
    for epoch in range(1,args.epochs+1):
        t=time.time(); tl,ta,_,_=run_epoch(model,train,criterion,opt,device); vl,va,_,_=run_epoch(model,val,criterion,None,device)
        history.append({'epoch':epoch,'train_loss':tl,'train_accuracy':ta,'val_loss':vl,'val_accuracy':va})
        print(f'Epoch {epoch}/{args.epochs} train={ta:.4f} val={va:.4f} ({time.time()-t:.1f}s)',flush=True)
        if va>best:
            best=va; torch.save({'state_dict':model.state_dict(),'classes':CLASSES,'best_val_accuracy':best,'initialised_from':'defect_resnet18.pth','training':'domain_randomisation_candidate'},CANDIDATE)
    # Final evaluation is on the untouched fixed test split.
    ck=torch.load(CANDIDATE,map_location=device,weights_only=False); model.load_state_dict(ck['state_dict'])
    _,acc,preds,truth=run_epoch(model,test,criterion,None,device)
    report={'candidate':str(CANDIDATE.name),'baseline_checkpoint_preserved':True,'device':str(device),'best_validation_accuracy':best,'test_accuracy':acc,'classification_report':classification_report(truth,preds,target_names=CLASSES,output_dict=True,zero_division=0),'confusion_matrix':confusion_matrix(truth,preds).tolist(),'history':history,'caveat':'NEU held-out performance does not establish cross-dataset generalisation. Compare against a separately labelled external set before promotion.'}
    OUTPUT_DIR.mkdir(exist_ok=True); (OUTPUT_DIR/'domain_candidate_report.json').write_text(json.dumps(report,indent=2))
    print(f'Candidate test accuracy: {acc:.4f}'); print(f'Candidate: {CANDIDATE}'); print(f'Report: {OUTPUT_DIR / "domain_candidate_report.json"}')
if __name__=='__main__': main()
