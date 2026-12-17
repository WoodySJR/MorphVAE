"""
MorphVAE: Advancing Morphological Design of Voxel-Based Soft Robots
with Variational Autoencoders (AAAI 2024).
"""

from typing import Any

from MorphVAE.VAE import VAE
from MorphVAE.custom_mlp import Exp, MLP
from MorphVAE.vec2morph import (
    compute_onehot_variance_diversity,
    morph_to_vec,
    operator,
    vec_to_morph,
)


def __getattr__(name: str) -> Any:
    if name in (
        "run_vae",
        "compute_selection_probabilities",
        "compute_vae_update_steps",
        "compute_exploration_quota",
    ):
        import MorphVAE.MorphVAE as _trainer

        return getattr(_trainer, name)
    raise AttributeError("module 'MorphVAE' has no attribute {!r}".format(name))


__all__ = [
    "Exp",
    "MLP",
    "VAE",
    "compute_exploration_quota",
    "compute_onehot_variance_diversity",
    "compute_selection_probabilities",
    "compute_vae_update_steps",
    "morph_to_vec",
    "operator",
    "run_vae",
    "vec_to_morph",
]
