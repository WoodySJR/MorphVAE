"""
Unified command-line argument parser for MorphVAE outer-loop generative
co-design and PPO inner-loop policy optimization.

All default hyperparameters match Section 4.1, Section 4.2, and Technical
Appendix C (Table 1) of Song et al., AAAI 2024.
"""

import argparse
from typing import List, Optional

import torch


DEFAULT_BENCHMARK_TASKS = [
    "Walker-v0",
    "Climber-v0",
    "UpStepper-v0",
    "Catcher-v0",
    "Carrier-v0",
    "Pusher-v0",
]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="MorphVAE: Advancing Morphological Design of Voxel-Based Soft Robots with Variational Autoencoders (AAAI 2024)"
    )

    # --- MorphVAE outer-loop & VAE architecture arguments (Table 1 & Section 4.2) ---
    mvae_group = parser.add_argument_group("MorphVAE Generative Co-Design")
    mvae_group.add_argument(
        "--variant",
        choices=["H", "B"],
        default="H",
        help="MorphVAE preset: 'H' (High-performance: tau=1.5, explore_rate=0) or 'B' (Biodiversity: tau=0.7, explore_rate=0.5, sim_thr=0.75)",
    )
    mvae_group.add_argument(
        "--tasks",
        nargs="+",
        default=list(DEFAULT_BENCHMARK_TASKS),
        help="EvoGym task suite for multi-task training (default: 6 benchmark tasks from Section 4.1)",
    )
    mvae_group.add_argument(
        "--pop-size",
        type=int,
        default=25,
        help="population size P generated per task per generation (default: 25; Table 1)",
    )
    mvae_group.add_argument(
        "--width",
        type=int,
        default=5,
        help="square voxel bounding-box width w (w x w grid, default: 5; Table 1)",
    )
    mvae_group.add_argument(
        "--generations",
        type=int,
        default=40,
        help="number of generations T (default: 40 -> 1000 evaluations per task; Section 4.3)",
    )
    mvae_group.add_argument(
        "--max-evaluations",
        type=int,
        default=1000,
        help="maximum evaluations per task (default: 1000; Table 1)",
    )
    mvae_group.add_argument(
        "--train-iters",
        type=int,
        default=1000,
        help="PPO policy update iterations per robot evaluation (default: 1000; Table 1)",
    )
    mvae_group.add_argument(
        "--num-cores",
        type=int,
        default=15,
        help="number of parallel PPO robot evaluation processes (default: 15)",
    )
    mvae_group.add_argument(
        "--hidden-layers",
        type=int,
        nargs="+",
        default=[128, 128, 128],
        help="MLP hidden layer dimensions for encoder and decoder (default: 128 128 128; Table 1)",
    )
    mvae_group.add_argument(
        "--y-emb",
        type=int,
        default=128,
        help="dimension of trainable task embeddings (default: 128; Table 1)",
    )
    mvae_group.add_argument(
        "--h-emb",
        type=int,
        default=128,
        help="dimension of continuous Gaussian latent h (default: 128)",
    )
    mvae_group.add_argument(
        "--vae-lr",
        type=float,
        default=1e-4,
        help="Adam learning rate for VAE ELBO optimization (default: 1e-4; Table 1)",
    )
    mvae_group.add_argument(
        "--vae-betas",
        type=float,
        nargs=2,
        default=[0.95, 0.999],
        metavar=("BETA1", "BETA2"),
        help="Adam beta1 and beta2 for VAE optimization (default: 0.95 0.999; Table 1)",
    )
    mvae_group.add_argument(
        "--num-iters-vae-low",
        type=int,
        default=50,
        help="initial VAE gradient steps m_1 in generation 0 (default: 50; Appendix C)",
    )
    mvae_group.add_argument(
        "--num-iters-vae-up",
        type=int,
        default=250,
        help="final VAE gradient steps m_T in last generation (default: 250; Appendix C)",
    )
    mvae_group.add_argument(
        "--sample-size",
        type=int,
        default=50,
        help="max morphologies n_t sampled per task per VAE update: min(pool_size, sample_size) (default: 50; Appendix C)",
    )
    mvae_group.add_argument(
        "--tau",
        type=float,
        default=None,
        help="selection temperature tau in Continuous Natural Selection Eq. (2) (overrides --variant default)",
    )
    mvae_group.add_argument(
        "--sim-thr",
        type=float,
        default=None,
        help="voxel-overlap ratio s in [0, 1] for Exploration-Exploitation Rebalancing (overrides --variant default)",
    )
    mvae_group.add_argument(
        "--explore-rate",
        type=float,
        default=None,
        help="initial exploration fraction beta_1 linearly annealed to 0 (overrides --variant default)",
    )
    mvae_group.add_argument(
        "--max-vae-attempts",
        type=int,
        default=400,
        help="upper bound on candidate proposals drawn from VAE per task before fallback (default: 400)",
    )
    mvae_group.add_argument(
        "--unconditional-posterior",
        action="store_true",
        default=False,
        help="use unconditional encoder q_phi(h|x) instead of task-conditional q_phi(h|x,y)",
    )
    mvae_group.add_argument(
        "--vae-cuda",
        action="store_true",
        default=False,
        help="train the VAE on CUDA GPU if available",
    )
    mvae_group.add_argument(
        "--experiment-name",
        type=str,
        default=None,
        help="custom folder name under saved_data/ (auto-generated if omitted)",
    )
    mvae_group.add_argument(
        "--save-root",
        type=str,
        default=None,
        help="parent directory for saved_data/ (defaults to repository root)",
    )
    mvae_group.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="overwrite existing experiment directory non-interactively",
    )
    mvae_group.add_argument(
        "--resume-gen",
        type=int,
        default=None,
        help="resume an existing experiment from 0-indexed generation G",
    )

    # --- PPO inner-loop policy optimization arguments (Appendix C Table 1) ---
    ppo_group = parser.add_argument_group("PPO Inner-Loop Policy Optimization")
    ppo_group.add_argument(
        "--algo", default="ppo", choices=["a2c", "ppo", "acktr"], help="RL algorithm (default: ppo)"
    )
    ppo_group.add_argument(
        "--gail", action="store_true", default=False, help="enable GAIL imitation learning"
    )
    ppo_group.add_argument(
        "--gail-experts-dir", default="./gail_experts", help="directory for GAIL demonstrations"
    )
    ppo_group.add_argument(
        "--gail-batch-size", type=int, default=128, help="GAIL batch size (default: 128)"
    )
    ppo_group.add_argument(
        "--gail-epoch", type=int, default=5, help="GAIL epochs (default: 5)"
    )
    ppo_group.add_argument(
        "--lr", type=float, default=2.5e-4, help="PPO learning rate (default: 2.5e-4; Table 1)"
    )
    ppo_group.add_argument(
        "--eps", type=float, default=1e-5, help="optimizer epsilon (default: 1e-5)"
    )
    ppo_group.add_argument(
        "--alpha", type=float, default=0.99, help="RMSprop alpha (default: 0.99)"
    )
    ppo_group.add_argument(
        "--gamma", type=float, default=0.99, help="reward discount factor (default: 0.99)"
    )
    ppo_group.add_argument(
        "--use-gae", action="store_true", default=True, help="use Generalized Advantage Estimation"
    )
    ppo_group.add_argument(
        "--gae-lambda", type=float, default=0.95, help="GAE lambda (default: 0.95; Table 1)"
    )
    ppo_group.add_argument(
        "--entropy-coef", type=float, default=0.01, help="entropy term coefficient (default: 0.01)"
    )
    ppo_group.add_argument(
        "--value-loss-coef", type=float, default=0.5, help="value loss coefficient (default: 0.5)"
    )
    ppo_group.add_argument(
        "--max-grad-norm", type=float, default=0.5, help="max gradient norm (default: 0.5)"
    )
    ppo_group.add_argument(
        "--seed", type=int, default=0, help="global random seed (default: 0)"
    )
    ppo_group.add_argument(
        "--cuda-deterministic",
        action="store_true",
        default=False,
        help="set deterministic cuDNN flags when using CUDA",
    )
    ppo_group.add_argument(
        "--num-processes",
        type=int,
        default=4,
        help="parallel environment sampling processes per robot (default: 4; Table 1)",
    )
    ppo_group.add_argument(
        "--num-steps",
        type=int,
        default=128,
        help="time steps per process per PPO iteration (default: 128; Table 1)",
    )
    ppo_group.add_argument(
        "--ppo-epoch",
        type=int,
        default=4,
        help="PPO epochs per iteration (default: 4; Table 1)",
    )
    ppo_group.add_argument(
        "--num-mini-batch",
        type=int,
        default=4,
        help="mini-batches per PPO epoch (default: 4; Table 1)",
    )
    ppo_group.add_argument(
        "--clip-param",
        type=float,
        default=0.1,
        help="PPO clip epsilon (default: 0.1; Table 1)",
    )
    ppo_group.add_argument(
        "--log-interval",
        type=int,
        default=100,
        help="log interval in updates (default: 100)",
    )
    ppo_group.add_argument(
        "--save-interval",
        type=int,
        default=100,
        help="save interval in updates (default: 100)",
    )
    ppo_group.add_argument(
        "--num-evals",
        type=int,
        default=1,
        help="deterministic evaluation episodes per check (default: 1)",
    )
    ppo_group.add_argument(
        "--eval-interval",
        type=int,
        default=50,
        help="evaluate controller every n updates (default: 50)",
    )
    ppo_group.add_argument(
        "--num-env-steps",
        type=int,
        default=10000000,
        help="upper bound on environment steps (terminated by --train-iters)",
    )
    ppo_group.add_argument(
        "--log-dir",
        default="logs",
        help="relative subdirectory for per-robot monitor logs (default: logs)",
    )
    ppo_group.add_argument(
        "--save-dir",
        default="./trained_models/",
        help="fallback directory for standalone policy saves",
    )
    ppo_group.add_argument(
        "--cuda",
        action="store_true",
        default=False,
        help="enable CUDA for PPO policy workers",
    )
    ppo_group.add_argument(
        "--no-cuda",
        action="store_true",
        default=True,
        help="run PPO policy workers on CPU (default: True)",
    )
    ppo_group.add_argument(
        "--use-proper-time-limits",
        action="store_true",
        default=False,
        help="account for time-limit truncations in return computation",
    )
    ppo_group.add_argument(
        "--recurrent-policy",
        action="store_true",
        default=False,
        help="use recurrent policy base",
    )
    ppo_group.add_argument(
        "--use-linear-lr-decay",
        action="store_true",
        default=True,
        help="use linear learning-rate decay schedule (default: True)",
    )
    return parser


def get_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    # Resolve MorphVAE-H vs MorphVAE-B preset defaults (Section 4.2)
    if args.variant == "H":
        default_tau = 1.5
        default_sim_thr = 0.0
        default_explore_rate = 0.0
    else:
        default_tau = 0.7
        default_sim_thr = 0.75
        default_explore_rate = 0.5

    if args.tau is None:
        args.tau = default_tau
    if args.sim_thr is None:
        args.sim_thr = default_sim_thr
    if args.explore_rate is None:
        args.explore_rate = default_explore_rate

    args.num_tasks = len(args.tasks)
    args.num_voxels = 5
    args.hidden_layers_g = list(args.hidden_layers)
    args.hidden_layers_p = list(args.hidden_layers)
    args.vae_betas = (float(args.vae_betas[0]), float(args.vae_betas[1]))

    if args.cuda:
        args.no_cuda = False
    args.cuda = (not args.no_cuda) and torch.cuda.is_available()
    args.vae_cuda = (args.vae_cuda or args.cuda) and torch.cuda.is_available()

    if args.recurrent_policy and args.algo not in ("a2c", "ppo"):
        parser.error("Recurrent policy is only supported for a2c and ppo.")

    return args
