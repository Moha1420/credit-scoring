"""Drift check: compare recent scores against training reference. Run on a schedule."""
import sys
import numpy as np
from .config import MODELS
from .metrics import psi


def check(recent_scores, threshold=0.25):
    ref = np.load(MODELS / "reference_scores.npy")
    value = psi(ref, recent_scores)
    status = "stable" if value < 0.1 else "moderate shift" if value < threshold else "RETRAIN"
    return {"psi": round(value, 4), "status": status}


if __name__ == "__main__":
    # usage: python -m src.monitor scores.npy
    print(check(np.load(sys.argv[1])))
