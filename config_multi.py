import torch
import os
from dataclasses import dataclass

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else "cuda" if torch.cuda.is_available()
    else "cpu"
)
print(f"🔧 Using device: {DEVICE}")

MODEL_NAME = "openai/clip-vit-base-patch32"
USE_CLIP_FEATURES = True
INPUT_SIZE = 224
NUM_CLASSES = 2
LABEL_MAP = {"REAL": 0, "FAKE": 1}
ID2LABEL = {0: "REAL", 1: "FAKE"}

BATCH_SIZE = 32
GRADIENT_ACCUMULATION_STEPS = 1
NUM_EPOCHS = 100
LEARNING_RATE = 5e-4
FREEZE_BACKBONE = False
WEIGHT_DECAY = 0.01
WARMUP_EPOCHS = 2
OPTIMIZER = "adamw"
LR_SCHEDULER = "cosine"
LAYER_WISE_LR_DECAY = False

USE_MIXED_PRECISION = False
RANDOM_SEED = 42
NUM_WORKERS = 2
PIN_MEMORY = False
PREFETCH_FACTOR = 2

DROPOUT_RATE = 0.15
STOCHASTIC_DEPTH = 0.1
AUGMENTATION_STRENGTH = "strong"

EARLY_STOPPING_PATIENCE = 15
EARLY_STOPPING_METRIC = "val_auc"
CHECKPOINT_METRIC = "val_auc"


@dataclass
class DatasetConfig:
    name: str
    data_root: str
    train_split: float = 0.8
    val_split: float = 0.1
    test_split: float = 0.1
    auto_prepare: bool = True
    description: str = ""


DATASETS = {
    "cifake": DatasetConfig(
        name="cifake",
        data_root="./data/cifake",
        description="CIFAKE: 120K balanced real (CIFAR-10) + fake (Stable Diffusion)"
    ),
    "artifact": DatasetConfig(
        name="artifact",
        data_root="./data/artifact",
        description="ArtiFact: AI-generated vs real images from Kaggle"
    ),
    "faces": DatasetConfig(
        name="faces",
        data_root="./data/faces",
        description="140k Real and Fake Faces: High-quality face dataset"
    ),
}

DEFAULT_DATASET = "cifake"

RESULTS_DIR = "./results"
os.makedirs(RESULTS_DIR, exist_ok=True)

EXPORT_ANALYTICS = {
    "training_curves": True,
    "confusion_matrix": True,
    "roc_curve": True,
    "pr_curve": True,
    "calibration_curve": True,
    "confidence_distribution": True,
    "gradcam_overlays": True,
    "embeddings_tsne": True,
    "embeddings_umap": True,
    "predictions_csv": True,
    "metrics_summary": True,
    "per_class_metrics": True,
    "fpr_tpr_table": True,
    "mcc": True,
}

GRADCAM_SAMPLES_PER_CLASS = 3

USE_TENSORBOARD = True
USE_CSV_LOGGING = True
SAVE_BEST_CHECKPOINT = True
SAVE_LAST_CHECKPOINT = True

print(f"✓ Config loaded: Model={MODEL_NAME}, Epochs={NUM_EPOCHS}, LR={LEARNING_RATE}")
print(f"✓ Mixed Precision={USE_MIXED_PRECISION}, Seed={RANDOM_SEED}")
