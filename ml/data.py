import hashlib, json, shutil
from pathlib import Path
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms
from .config import RAW_DIR, SPLIT_DIR, PREFIX_TO_CLASS, CLASSES, IMAGE_SIZE, SEED

EXTS = {".bmp",".png",".jpg",".jpeg",".tif",".tiff"}

def class_for(path):
    prefix = path.stem.split("_")[0]
    if prefix not in PREFIX_TO_CLASS:
        raise ValueError(f"Unknown NEU-CLS prefix in {path.name}")
    return PREFIX_TO_CLASS[prefix]

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024), b""): h.update(chunk)
    return h.hexdigest()

def create_splits(raw_dir=RAW_DIR, output_dir=SPLIT_DIR, force=False):
    paths = sorted(p for p in Path(raw_dir).rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    if not paths: raise FileNotFoundError(f"No images found in {raw_dir}")
    unique, seen, duplicates = [], {}, []
    for p in paths:
        cls, sha = class_for(p), digest(p)
        if sha in seen: duplicates.append({"file":p.name,"duplicate_of":seen[sha]})
        else:
            seen[sha] = p.name
            unique.append((p,cls))
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()) and not force:
        raise FileExistsError(f"{output_dir} already exists; use --force to rebuild.")
    if output_dir.exists(): shutil.rmtree(output_dir)
    for split in ("train","val","test"):
        for cls in CLASSES: (output_dir/split/cls).mkdir(parents=True,exist_ok=True)
    labels = [cls for _,cls in unique]
    train, temp = train_test_split(unique,test_size=.30,random_state=SEED,stratify=labels)
    val, test = train_test_split(temp,test_size=.50,random_state=SEED,stratify=[c for _,c in temp])
    assignments = {"train":train,"val":val,"test":test}
    counts = {}
    for split, rows in assignments.items():
        counts[split] = {}
        for src, cls in rows:
            shutil.copy2(src,output_dir/split/cls/src.name)
            counts[split][cls] = counts[split].get(cls,0)+1
    report = {"seed":SEED,"strategy":"stratified 70/15/15 after exact SHA-256 deduplication",
              "original_images":len(paths),"unique_images":len(unique),"removed_exact_duplicates":len(duplicates),
              "duplicates":duplicates,"counts":counts,"class_names":CLASSES}
    (output_dir/"split_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    return report

class NEUDataset(Dataset):
    def __init__(self, split, training=False, root=SPLIT_DIR):
        self.classes=CLASSES
        self.samples=[]
        for i,cls in enumerate(CLASSES):
            self.samples += [(p,i) for p in sorted((Path(root)/split/cls).glob("*")) if p.suffix.lower() in EXTS]
        if not self.samples: raise FileNotFoundError(f"No {split} images. Run scripts/prepare_data.py first.")
        ops=[transforms.Resize((IMAGE_SIZE,IMAGE_SIZE))]
        if training:
            # Conservative domain randomisation for changes in illumination and acquisition.
            # Geometry stays mild so the defect morphology is not destroyed.
            ops += [
                transforms.RandomHorizontalFlip(),
                transforms.RandomRotation(8),
                transforms.RandomApply([transforms.ColorJitter(brightness=0.22, contrast=0.28)], p=0.75),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.15),
                transforms.RandomAutocontrast(p=0.15),
            ]
        ops += [transforms.Grayscale(num_output_channels=3),transforms.ToTensor(),
                transforms.Normalize([.485,.456,.406],[.229,.224,.225])]
        self.transform=transforms.Compose(ops)
    def __len__(self): return len(self.samples)
    def __getitem__(self,index):
        path,label=self.samples[index]
        with Image.open(path) as im: tensor=self.transform(im.convert("L"))
        return tensor,label
