from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "dataset" / "raw" / "NEU-CLS"
SPLIT_DIR = ROOT / "dataset" / "splits"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"
PREFIX_TO_CLASS = {"Cr":"crazing","In":"inclusion","Pa":"patches","PS":"pitted_surface","RS":"rolled-in_scale","Sc":"scratches"}
CLASSES = list(PREFIX_TO_CLASS.values())
IMAGE_SIZE = 224
SEED = 42
