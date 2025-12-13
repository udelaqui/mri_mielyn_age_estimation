import numpy as np
import torch

def get_sample_weights(labels, weight_type: str = "None"):
    """
    Simple helper for class-balancing with WeightedRandomSampler.

    labels: 1D array-like of integer class labels.
    weight_type:
      - "None"       : all samples weight 1
      - "inverse"    : 1 / class_frequency
      - "manual_2_8" : example manual scheme (minor classes upweighted)
      - "manual_3_7" : another manual scheme

    For your current experiments (weight_type=None) this function
    will just return all ones, but it needs to exist so the import
    doesn't crash.
    """
    labels = np.asarray(labels)

    if weight_type == "inverse":
        unique, counts = np.unique(labels, return_counts=True)
        freq = dict(zip(unique, counts))
        weights = np.array([1.0 / freq[l] for l in labels], dtype=np.float32)

    elif weight_type in ("manual_2_8", "manual_3_7"):
        # Simple heuristic: rarer classes get larger weights
        unique, counts = np.unique(labels, return_counts=True)
        max_count = counts.max()
        freq = dict(zip(unique, counts))
        weights = np.array([max_count / freq[l] for l in labels], dtype=np.float32)

    else:
        # "None" or unknown: uniform weights
        weights = np.ones(len(labels), dtype=np.float32)

    return torch.as_tensor(weights, dtype=torch.float32)