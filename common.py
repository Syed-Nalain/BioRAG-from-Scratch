"""Shared paths/helpers. Puts starter/ on sys.path so every part can import it."""
import sys
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parent
STARTER = ROOT / "starter"
RESULTS = ROOT / "results"
CKPT = ROOT / "checkpoints"          # trained weights (git-ignored, upload to HF/Drive)
UHAT_ROOT = STARTER / "data" / "uhat"
for p in (str(STARTER), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)
RESULTS.mkdir(exist_ok=True)
CKPT.mkdir(exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def count_params(model):
    return sum(p.numel() for p in model.parameters())
