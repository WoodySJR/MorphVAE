"""
Main CLI entrypoint for MorphVAE-H (high-performance) and MorphVAE-B (biodiversity)
multi-task soft-robot co-design (Song et al., AAAI 2024).

Example usage:
  # MorphVAE-H across the 6 AAAI 2024 benchmark tasks (tau=1.5)
  python main.py --variant H --seed 0

  # MorphVAE-B with Exploration-Exploitation Rebalancing (tau=0.7, explore_rate=0.5, sim_thr=0.75)
  python main.py --variant B --seed 0
"""

import random
import time

import numpy as np
import pyro
import torch

from MorphVAE.MorphVAE import run_vae
from ppo.arguments import get_args


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    pyro.set_rng_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main() -> None:
    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    args = get_args()
    set_global_seeds(args.seed)

    exp_name = args.experiment_name or "MorphVAE-{}_seed{}_{}".format(
        args.variant,
        args.seed,
        time.strftime("%Y-%m-%d-%H_%M_%S", time.localtime()),
    )

    run_vae(
        experiment_name=exp_name,
        structure_shape=(args.width, args.width),
        pop_size=args.pop_size,
        max_evaluations=args.max_evaluations,
        train_iters=args.train_iters,
        num_cores=args.num_cores,
        args=args,
        generations=args.generations,
    )


if __name__ == "__main__":
    main()
