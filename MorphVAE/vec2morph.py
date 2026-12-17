"""
One-hot encoding, decoding, voxel-overlap similarity, and diversity utilities
for 2D voxel-based soft robots (VSRs).
"""

from typing import Optional, Sequence, Union

import numpy as np
import torch
import torch.nn.functional as F

NUM_VOXEL_TYPES = 5


def operator(width: int, num_voxels: int = NUM_VOXEL_TYPES) -> torch.Tensor:
    """
    Linear projection matrix mapping `(N, width^2 * num_voxels)` one-hot vectors
    back to `(N, width^2)` integer material IDs.
    """
    num_cells = int(width) ** 2
    op = torch.zeros((num_voxels * num_cells, num_cells), dtype=torch.float32)
    weights = torch.arange(num_voxels, dtype=torch.float32)
    for i in range(num_cells):
        op[num_voxels * i : num_voxels * (i + 1), i] = weights
    return op


def morph_to_vec(
    robots: Union[np.ndarray, torch.Tensor],
    num_voxels: int = NUM_VOXEL_TYPES,
) -> torch.Tensor:
    """
    Encode a single `(W, W)` morphology or batch `(N, W, W)` into flattened
    one-hot vectors of shape `(N, W * W * num_voxels)`.
    """
    tensor = torch.as_tensor(robots, dtype=torch.long)
    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim != 3:
        raise ValueError(
            "Expected 2D `(W, W)` or 3D `(N, W, W)` morphology tensor, got shape {}".format(
                tuple(tensor.shape)
            )
        )
    if tensor.numel() > 0 and (int(tensor.min()) < 0 or int(tensor.max()) >= num_voxels):
        raise ValueError(
            "Voxel IDs must lie in [0, {}], got [{}, {}]".format(
                num_voxels - 1, int(tensor.min()), int(tensor.max())
            )
        )
    one_hot = F.one_hot(tensor, num_classes=num_voxels).to(torch.float32)
    return one_hot.reshape(tensor.shape[0], -1)


def vec_to_morph(
    robots: torch.Tensor,
    operator_2: Optional[torch.Tensor] = None,
    width: int = 5,
    num_voxels: int = NUM_VOXEL_TYPES,
) -> torch.Tensor:
    """Decode `(N, W * W * num_voxels)` one-hot vectors into `(N, W, W)` integer grids."""
    vec = torch.as_tensor(robots, dtype=torch.float32)
    if vec.ndim == 1:
        vec = vec.unsqueeze(0)
    if operator_2 is None:
        operator_2 = operator(width=width, num_voxels=num_voxels).to(vec.device)
    else:
        operator_2 = operator_2.to(dtype=torch.float32, device=vec.device)
    decoded = torch.mm(vec, operator_2)
    return torch.round(decoded).to(torch.long).reshape(vec.shape[0], width, width)


def compute_onehot_variance_diversity(
    bodies: Sequence[np.ndarray],
    num_voxels: int = NUM_VOXEL_TYPES,
    ddof: int = 0,
) -> Optional[float]:
    """
    Morphological diversity metric defined in Technical Appendix D of Song et al. (AAAI 2024):

        diversity = (1 / n) * sum_{j=1}^{5*w^2} sum_{i=1}^{n} (x_tilde_{ij} - mean_j)^2

    Returns `None` when fewer than 2 robot designs are provided (`n <= 1`, matching Figure 6).
    """
    n = len(bodies)
    if n <= 1:
        return None
    stacked = np.stack([np.asarray(b, dtype=np.int64) for b in bodies], axis=0)
    one_hot = morph_to_vec(stacked, num_voxels=num_voxels).cpu().numpy()
    return float(np.sum(np.var(one_hot, axis=0, ddof=ddof)))
