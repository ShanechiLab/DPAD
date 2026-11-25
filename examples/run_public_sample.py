"""Shared public-sample entry point for either backend, from the repo root.

The implementation, NumPy data loader and scoring functions have one source
under pytorch/. The TensorFlow execution path does not import PyTorch.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pytorch/examples"))
from public_tutorial import main


if __name__ == "__main__":
    main()
