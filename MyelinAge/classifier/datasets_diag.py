# classifier/datasets_diag.py
import sys
from pathlib import Path

# Make sure project root is on sys.path (same trick as in datasets.py)
p_dir = str(Path(__file__).absolute().parents[1])
if p_dir not in sys.path:
    sys.path.insert(0, p_dir)

import numpy as np

from classifier.datasets import NiftiDataset


class NiftiDatasetDiag(NiftiDataset):
    """
    Wraps the existing NiftiDataset to also return a diagnosis meta-class.

    Returns:
        (x, y, diag) where:
          x    : image tensor (same as original NiftiDataset)
          y    : target label (myelin_group / age / etc.)
          diag : integer meta_class (0..6 or whatever you use)
    """
    def __init__(self, *args, diag_labels=None, **kwargs):
        # Call original NiftiDataset.__init__
        super().__init__(*args, **kwargs)

        if diag_labels is None:
            raise ValueError("diag_labels must be provided for NiftiDatasetDiag.")

        self.diag_labels = np.array(diag_labels)

        if len(self.diag_labels) != len(self.subjects):
            raise ValueError(
                f"diag_labels length ({len(self.diag_labels)}) does not match "
                f"number of subjects ({len(self.subjects)})."
            )

    def __getitem__(self, idx: int):
        # Original returns (x, label)
        x, y = super().__getitem__(idx)
        diag = int(self.diag_labels[idx])
        return x, y, diag
