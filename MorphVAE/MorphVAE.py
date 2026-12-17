"""
MorphVAE outer-loop multi-task generative co-design engine.

Implements Algorithm 1 (Continuous Natural Selection) and Algorithm 2
(Exploration-Exploitation Rebalancing & Multi-Task VAE Bootstrapping) of:
  "MorphVAE: Advancing Morphological Design of Voxel-Based Soft Robots with
   Variational Autoencoders"
  Junru Song, Yang Yang, Wei Peng, Weien Zhou, Feifei Wang, Wen Yao (AAAI 2024).
"""

import json
import math
import os
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyro
from pyro.infer import Trace_ELBO
import torch

_CURR_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.abspath(os.path.join(_CURR_DIR, ".."))
for _p in (
    os.path.abspath(os.path.join(_ROOT_DIR, "..", "externals", "pytorch_a2c_ppo_acktr_gail")),
    os.path.join(_ROOT_DIR, "externals", "pytorch_a2c_ppo_acktr_gail"),
    _ROOT_DIR,
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

from evogym import hashable, sample_robot
from evogym.utils import get_full_connectivity, has_actuator, is_connected

from MorphVAE.VAE import VAE
from MorphVAE.vec2morph import morph_to_vec, operator, vec_to_morph
from ppo.arguments import get_args
from ppo.run import run_ppo
import utils.mp_group as mp
from utils.algo_utils import Structure, TerminationCondition


def compute_selection_probabilities(
    fitnesses: Sequence[float],
    tau: float,
) -> np.ndarray:
    """
    Numerically stable Boltzmann selection probabilities for Continuous Natural
    Selection (Equation 2 & Algorithm 1):

        P(x_i^h) = exp(tau * f_i^h) / sum_{k=1}^K exp(tau * f_k^h)
    """
    scores = np.asarray(fitnesses, dtype=np.float64)
    if scores.size == 0:
        raise ValueError("Cannot compute selection probabilities on empty pool.")
    scaled = scores * float(tau)
    scaled = scaled - np.max(scaled)
    weights = np.exp(scaled)
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        return np.full(scores.shape, 1.0 / float(scores.size), dtype=np.float64)
    return weights / total


def compute_vae_update_steps(
    generation: int,
    total_generations: int,
    low: int = 50,
    up: int = 250,
) -> int:
    """
    Linearly increasing schedule `m_t` of VAE gradient updates per generation
    from `low` (50) to `up` (250) (Section 3.3 & Technical Appendix C).
    """
    if total_generations <= 1:
        return int(low)
    ratio = float(generation) / float(total_generations - 1)
    return int(round(float(low) + ratio * float(up - low)))


def compute_exploration_quota(
    pop_size: int,
    generation: int,
    total_generations: int,
    explore_rate: float,
) -> int:
    """
    Linearly decreasing number of exploration samples `ceil(P * beta_t)` per task,
    annealing `beta_t` from `explore_rate` (0.5 in MorphVAE-B) down to 0
    (Section 3.3 & Technical Appendix C).
    """
    if explore_rate <= 0.0:
        return 0
    if total_generations <= 1:
        beta_t = float(explore_rate)
    else:
        beta_t = float(explore_rate) * float(total_generations - 1 - generation) / float(
            total_generations - 1
        )
    return int(math.ceil(float(pop_size) * max(0.0, beta_t)))


def _append_jsonl(path: str, record: Dict[str, Any]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _sample_unique_random_valid_robot(
    width: int,
    seen_hashes: Dict[str, bool],
    max_tries: int = 2000,
) -> np.ndarray:
    """Sample a valid `(width, width)` robot via EvoGym avoiding `seen_hashes`."""
    last_body: Optional[np.ndarray] = None
    for _ in range(max_tries):
        robo, _ = sample_robot((width, width))
        body_int = np.asarray(robo, dtype=np.int64)
        last_body = body_int
        if hashable(body_int) not in seen_hashes:
            return body_int
    assert last_body is not None
    return last_body


def _restore_state_for_resume(
    home_path: str,
    start_gen: int,
    num_tasks: int,
    width: int,
    model: VAE,
    optimizer_model: torch.optim.Optimizer,
) -> Tuple[
    Dict[int, List[float]],
    Dict[int, torch.Tensor],
    Dict[int, torch.Tensor],
    Dict[int, Dict[str, bool]],
]:
    """
    Reload morphology pools `(all_bodies, all_tasks, fitnesses, task_hashes)`
    and VAE checkpoint up through `start_gen - 1` so resuming at `start_gen`
    continues cleanly without losing prior design experience or optimizer state.
    """
    fitnesses: Dict[int, List[float]] = {k: [] for k in range(num_tasks)}
    body_vecs: Dict[int, List[torch.Tensor]] = {k: [] for k in range(num_tasks)}
    task_hashes: Dict[int, Dict[str, bool]] = {k: {} for k in range(num_tasks)}

    for g in range(start_gen):
        gdir = os.path.join(home_path, "generation_{}".format(g))
        out_path = os.path.join(gdir, "output{}.txt".format(g))
        if not os.path.isfile(out_path):
            out_path = os.path.join(gdir, "output.txt")
        struct_dir = os.path.join(gdir, "structure")
        if not (os.path.isfile(out_path) and os.path.isdir(struct_dir)):
            raise FileNotFoundError(
                "Cannot resume at generation {}: missing generation_{} artifacts.".format(
                    start_gen, g
                )
            )

        with open(out_path, "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.strip().split()
                if len(parts) < 3:
                    continue
                t_id, lbl, fit = int(parts[0]), parts[1], float(parts[2])
                if t_id < 0 or t_id >= num_tasks:
                    continue
                npz_path = os.path.join(
                    struct_dir, "task-{}_struct-{}.npz".format(t_id, lbl)
                )
                z = np.load(npz_path)
                body = np.asarray(z[z.files[0]], dtype=np.int64)
                if body.shape != (width, width):
                    raise ValueError(
                        "Structure {} has shape {}, expected ({}, {})".format(
                            npz_path, body.shape, width, width
                        )
                    )
                fitnesses[t_id].append(fit)
                body_vecs[t_id].append(morph_to_vec(body))
                task_hashes[t_id][hashable(body)] = True

    all_bodies: Dict[int, torch.Tensor] = {}
    all_tasks: Dict[int, torch.Tensor] = {}
    for k in range(num_tasks):
        if body_vecs[k]:
            all_bodies[k] = torch.cat(body_vecs[k], dim=0).float()
            n_k = all_bodies[k].size(0)
            t_mat = torch.zeros((n_k, num_tasks), dtype=torch.float32)
            t_mat[:, k] = 1.0
            all_tasks[k] = t_mat

    if start_gen > 0:
        prev_ckpt = os.path.join(
            home_path, "generation_{}".format(start_gen - 1), "vae_checkpoint.pt"
        )
        if os.path.isfile(prev_ckpt):
            try:
                ckpt = torch.load(prev_ckpt, map_location=model.device, weights_only=False)
            except TypeError:
                ckpt = torch.load(prev_ckpt, map_location=model.device)
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                optimizer_model.load_state_dict(ckpt["optimizer_state_dict"])

    return fitnesses, all_bodies, all_tasks, task_hashes


def run_vae(
    experiment_name: str,
    structure_shape: Tuple[int, int],
    pop_size: int,
    max_evaluations: int,
    train_iters: int,
    num_cores: int,
    args: Any,
    generations: int,
) -> Dict[str, Any]:
    """
    Execute multi-task MorphVAE evolutionary co-design across `args.tasks`.
    """
    pyro.clear_param_store()

    env_tasks: List[str] = list(
        getattr(
            args,
            "tasks",
            [
                "Walker-v0",
                "Climber-v0",
                "UpStepper-v0",
                "Catcher-v0",
                "Carrier-v0",
                "Pusher-v0",
            ],
        )
    )
    num_tasks = len(env_tasks)
    width = int(getattr(args, "width", structure_shape[0]))
    structure_shape = (width, width)
    pop_size = int(pop_size)
    generations = int(generations)
    max_evaluations = int(max_evaluations)
    train_iters = int(train_iters)
    num_cores = int(num_cores)

    task_id_name_mapper = {idx: name for idx, name in enumerate(env_tasks)}

    hidden_g = list(getattr(args, "hidden_layers_g", [128, 128, 128]))
    hidden_p = list(getattr(args, "hidden_layers_p", [128, 128, 128]))
    y_emb = int(getattr(args, "y_emb", 128))
    h_emb = int(getattr(args, "h_emb", 128))
    vae_lr = float(getattr(args, "vae_lr", 1e-4))
    vae_betas = tuple(getattr(args, "vae_betas", (0.95, 0.999)))
    num_iters_low = int(getattr(args, "num_iters_vae_low", 50))
    num_iters_up = int(getattr(args, "num_iters_vae_up", 250))
    max_sample_size = int(getattr(args, "sample_size", 50))
    tau = float(getattr(args, "tau", 1.5))
    sim_thr = float(getattr(args, "sim_thr", 0.0))
    explore_rate = float(getattr(args, "explore_rate", 0.0))
    max_vae_attempts = int(getattr(args, "max_vae_attempts", 400))
    conditional_posterior = not bool(getattr(args, "unconditional_posterior", False))
    use_vae_cuda = bool(getattr(args, "vae_cuda", False)) and torch.cuda.is_available()

    save_root = getattr(args, "save_root", None) or _ROOT_DIR
    overwrite = bool(getattr(args, "overwrite", False))
    resume_gen = getattr(args, "resume_gen", None)
    seed = int(getattr(args, "seed", 0))

    # 1. Initialize MorphVAE model and persistent Adam optimizer
    model = VAE(
        y_size=num_tasks,
        x_size=width,
        num_voxels=5,
        hidden_layers_g=hidden_g,
        hidden_layers_p=hidden_p,
        y_emb=y_emb,
        h_emb=h_emb,
        conditional_posterior=conditional_posterior,
        use_cuda=use_vae_cuda,
    )
    optimizer_model = torch.optim.Adam(
        model.parameters(),
        lr=vae_lr,
        betas=(float(vae_betas[0]), float(vae_betas[1])),
    )
    elbo = Trace_ELBO()
    operator_2 = operator(width)

    # 2. Manage experiment directory ONCE before entering the generation loop
    home_path = os.path.join(save_root, "saved_data", experiment_name)
    start_gen = 0
    is_continuing = False

    if os.path.exists(home_path):
        if resume_gen is not None:
            start_gen = int(resume_gen)
            is_continuing = True
        elif overwrite:
            shutil.rmtree(home_path)
            os.makedirs(home_path, exist_ok=True)
        elif sys.stdin is not None and sys.stdin.isatty():
            print("THIS EXPERIMENT ({}) ALREADY EXISTS".format(experiment_name))
            print("Override? (y/n/c): ", end="", flush=True)
            ans = input().strip().lower()
            if ans == "y":
                shutil.rmtree(home_path)
                os.makedirs(home_path, exist_ok=True)
            elif ans == "c":
                print("Enter gen to start training on (0-indexed): ", end="", flush=True)
                start_gen = int(input().strip())
                is_continuing = True
            else:
                return {}
        else:
            raise FileExistsError(
                "Experiment directory {} already exists. Pass --overwrite or --resume-gen <g>.".format(
                    home_path
                )
            )
    else:
        if resume_gen is not None:
            raise FileNotFoundError(
                "Cannot resume non-existent experiment directory: {}".format(home_path)
            )
        os.makedirs(home_path, exist_ok=True)

    meta_txt_path = os.path.join(home_path, "metadata.txt")
    meta_json_path = os.path.join(home_path, "metadata.json")
    vae_loss_path = os.path.join(home_path, "vae_loss.txt")
    valid_num_path = os.path.join(home_path, "valid_num.txt")
    history_path = os.path.join(home_path, "history.jsonl")

    if not is_continuing:
        with open(meta_txt_path, "w", encoding="utf-8") as f:
            f.write("POP_SIZE: {}\n".format(pop_size))
            f.write("STRUCTURE_SHAPE: {} {}\n".format(width, width))
            f.write("MAX_EVALUATIONS: {}\n".format(max_evaluations))
            f.write("TRAIN_ITERS: {}\n".format(train_iters))
            f.write("GENERATIONS: {}\n".format(generations))
            f.write("NUM_TASKS: {}\n".format(num_tasks))
            f.write("TASKS: {}\n".format(" ".join(env_tasks)))

        with open(meta_json_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "experiment_name": experiment_name,
                    "variant": getattr(args, "variant", "H"),
                    "tasks": env_tasks,
                    "seed": seed,
                    "pop_size": pop_size,
                    "structure_shape": [width, width],
                    "generations": generations,
                    "max_evaluations": max_evaluations,
                    "train_iters": train_iters,
                    "num_cores": num_cores,
                    "hidden_layers": hidden_g,
                    "y_emb": y_emb,
                    "h_emb": h_emb,
                    "vae_lr": vae_lr,
                    "vae_betas": list(vae_betas),
                    "num_iters_vae_low": num_iters_low,
                    "num_iters_vae_up": num_iters_up,
                    "sample_size": max_sample_size,
                    "tau": tau,
                    "sim_thr": sim_thr,
                    "explore_rate": explore_rate,
                    "conditional_posterior": conditional_posterior,
                },
                f,
                indent=2,
            )

        fitnesses: Dict[int, List[float]] = {k: [] for k in range(num_tasks)}
        all_bodies: Dict[int, torch.Tensor] = {}
        all_tasks: Dict[int, torch.Tensor] = {}
        task_archive_hashes: Dict[int, Dict[str, bool]] = {
            k: {} for k in range(num_tasks)
        }
    else:
        (
            fitnesses,
            all_bodies,
            all_tasks,
            task_archive_hashes,
        ) = _restore_state_for_resume(
            home_path=home_path,
            start_gen=start_gen,
            num_tasks=num_tasks,
            width=width,
            model=model,
            optimizer_model=optimizer_model,
        )
        print(
            "Resumed MorphVAE at generation {} ({} prior evaluations per task).".format(
                start_gen, len(fitnesses[0])
            )
        )

    tc = TerminationCondition(train_iters)
    num_cells_float = float(width * width)

    for generation in range(start_gen, generations):
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        prior_evals_per_task = len(fitnesses[0])
        if prior_evals_per_task >= max_evaluations:
            break

        curr_pop_size = min(pop_size, max_evaluations - prior_evals_per_task)
        explore_quota = (
            compute_exploration_quota(
                curr_pop_size, generation, generations, explore_rate
            )
            if generation > 0
            else 0
        )
        exploit_quota = curr_pop_size - explore_quota

        gen_dir = os.path.join(home_path, "generation_{}".format(generation))
        save_path_structure = os.path.join(gen_dir, "structure")
        save_path_controller = os.path.join(gen_dir, "controller")
        save_path_latent = os.path.join(gen_dir, "type")
        os.makedirs(save_path_structure, exist_ok=True)
        os.makedirs(save_path_controller, exist_ok=True)
        os.makedirs(save_path_latent, exist_ok=True)

        structures: List[Structure] = []
        latent_dist: Dict[str, np.ndarray] = {}
        nums_drawn: Dict[int, int] = {k: 0 for k in range(num_tasks)}
        nums_valid: Dict[int, int] = {k: 0 for k in range(num_tasks)}

        # =====================================================================
        # Step 1 (Algorithm 2): Propose robot morphologies with MorphVAE
        # =====================================================================
        for task_id in range(num_tasks):
            gen_hashes: Dict[str, bool] = {}
            combined_seen = dict(task_archive_hashes[task_id])

            num_explorations = 0
            num_exploitations = 0
            has_pool = task_id in all_bodies and all_bodies[task_id].numel() > 0

            while len(gen_hashes) < curr_pop_size and nums_drawn[task_id] < max_vae_attempts:
                robos_vec, hs_vec = model.propose_for_task(task_id, curr_pop_size)
                nums_drawn[task_id] += int(robos_vec.size(0))

                if generation > 0 and has_pool and explore_rate > 0.0 and sim_thr > 0.0:
                    sims = (
                        torch.mm(robos_vec.float(), all_bodies[task_id].float().T)
                        / num_cells_float
                    )
                else:
                    sims = None

                robos_grid = vec_to_morph(robos_vec, operator_2, width).numpy()
                hs_np = hs_vec.numpy()

                for robo_idx in range(robos_grid.shape[0]):
                    cand = np.asarray(robos_grid[robo_idx], dtype=np.int64)
                    valid = bool(is_connected(cand) and has_actuator(cand))
                    if valid:
                        nums_valid[task_id] += 1
                    if not valid or len(gen_hashes) >= curr_pop_size:
                        continue

                    h_key = hashable(cand)
                    if h_key in combined_seen:
                        continue

                    slot_idx = len(gen_hashes)
                    if sims is None:
                        flag = "vae"
                        accept = True
                    else:
                        is_exploit = bool((sims[robo_idx, :] >= sim_thr).any().item())
                        if (not is_exploit) and num_explorations < explore_quota:
                            flag = "ore"
                            num_explorations += 1
                            accept = True
                        elif is_exploit and num_exploitations < exploit_quota:
                            flag = "oit"
                            num_exploitations += 1
                            accept = True
                        else:
                            accept = False

                    if accept:
                        lbl = "{}{}".format(slot_idx, flag)
                        structures.append(
                            Structure(
                                cand,
                                get_full_connectivity(cand),
                                lbl,
                                task_id=task_id,
                            )
                        )
                        latent_dist["{}-{}".format(task_id, slot_idx)] = hs_np[robo_idx]
                        gen_hashes[h_key] = True
                        combined_seen[h_key] = True

            # Fallback A: fill remaining exploration slots via EvoGym random sampling
            if len(gen_hashes) < curr_pop_size and num_explorations < explore_quota:
                needed_exp = min(
                    explore_quota - num_explorations,
                    curr_pop_size - len(gen_hashes),
                )
                for _ in range(needed_exp):
                    cand = _sample_unique_random_valid_robot(width, combined_seen)
                    h_infer = model.infer_latent(morph_to_vec(cand), task_id).numpy()[0]
                    slot_idx = len(gen_hashes)
                    lbl = "{}ran".format(slot_idx)
                    structures.append(
                        Structure(
                            cand,
                            get_full_connectivity(cand),
                            lbl,
                            task_id=task_id,
                        )
                    )
                    latent_dist["{}-{}".format(task_id, slot_idx)] = h_infer
                    h_key = hashable(cand)
                    gen_hashes[h_key] = True
                    combined_seen[h_key] = True
                    num_explorations += 1

            # Fallback B: fill any remaining slots directly from VAE (with bounded fallback)
            extra_rounds = 0
            while len(gen_hashes) < curr_pop_size and extra_rounds < 50:
                extra_rounds += 1
                robos_vec, hs_vec = model.propose_for_task(task_id, curr_pop_size)
                robos_grid = vec_to_morph(robos_vec, operator_2, width).numpy()
                hs_np = hs_vec.numpy()
                for robo_idx in range(robos_grid.shape[0]):
                    if len(gen_hashes) >= curr_pop_size:
                        break
                    cand = np.asarray(robos_grid[robo_idx], dtype=np.int64)
                    h_key = hashable(cand)
                    if (
                        h_key not in combined_seen
                        and is_connected(cand)
                        and has_actuator(cand)
                    ):
                        slot_idx = len(gen_hashes)
                        lbl = "{}vae".format(slot_idx)
                        structures.append(
                            Structure(
                                cand,
                                get_full_connectivity(cand),
                                lbl,
                                task_id=task_id,
                            )
                        )
                        latent_dist["{}-{}".format(task_id, slot_idx)] = hs_np[robo_idx]
                        gen_hashes[h_key] = True
                        combined_seen[h_key] = True

            while len(gen_hashes) < curr_pop_size:
                cand = _sample_unique_random_valid_robot(width, combined_seen)
                h_infer = model.infer_latent(morph_to_vec(cand), task_id).numpy()[0]
                slot_idx = len(gen_hashes)
                lbl = "{}ran".format(slot_idx)
                structures.append(
                    Structure(
                        cand,
                        get_full_connectivity(cand),
                        lbl,
                        task_id=task_id,
                    )
                )
                latent_dist["{}-{}".format(task_id, slot_idx)] = h_infer
                h_key = hashable(cand)
                gen_hashes[h_key] = True
                combined_seen[h_key] = True

            task_archive_hashes[task_id] = combined_seen

        # Log proposal validity rates and save structures
        with open(valid_num_path, "a", encoding="utf-8") as f:
            for task_id in range(num_tasks):
                drawn = max(1, nums_drawn[task_id])
                rate = float(nums_valid[task_id]) / float(drawn)
                f.write(
                    "{}\t\t{}\t\t{}\t\t{}\t\t{:.6f}\n".format(
                        generation, task_id, nums_drawn[task_id], nums_valid[task_id], rate
                    )
                )

        for st in structures:
            slot_prefix = str(st.label)[:-3]
            np.savez(
                os.path.join(
                    save_path_structure,
                    "task-{}_struct-{}".format(st.task_id, st.label),
                ),
                st.body,
                st.connections,
            )
            np.savez(
                os.path.join(
                    save_path_latent,
                    "task-{}_struct-{}".format(st.task_id, st.label),
                ),
                latent_dist["{}-{}".format(st.task_id, slot_prefix)],
            )

        # =====================================================================
        # Step 2 (Algorithm 2): Evaluate robot designs via inner-loop PPO
        # =====================================================================
        group = mp.Group()
        for job_idx, st in enumerate(structures):
            ppo_args = (
                job_idx,
                args,
                task_id_name_mapper[st.task_id],
                st,
                tc,
                (save_path_controller, st.label),
            )
            group.add_job(run_ppo, ppo_args, callback=st.set_reward)
        group.run_jobs(num_cores)

        for st in structures:
            st.compute_fitness()

        tasks_structures: List[List[Structure]] = []
        for task_id in range(num_tasks):
            t_slice = structures[task_id * curr_pop_size : (task_id + 1) * curr_pop_size]
            for idx_in_gen, st in enumerate(t_slice):
                _append_jsonl(
                    history_path,
                    {
                        "generation": generation,
                        "task_id": task_id,
                        "task_name": task_id_name_mapper[task_id],
                        "eval_index": len(fitnesses[task_id]) + idx_in_gen + 1,
                        "label": str(st.label),
                        "fitness": float(st.fitness),
                        "body": np.asarray(st.body, dtype=np.int64).tolist(),
                    },
                )
            t_sorted = sorted(t_slice, key=lambda item: item.fitness, reverse=True)
            tasks_structures.append(t_sorted)

        # Save ranking files (`output{g}.txt` for legacy compatibility + `output.txt`)
        ranking_lines = []
        for t_list in tasks_structures:
            for st in t_list:
                ranking_lines.append(
                    "{}\t\t{}\t\t{}\n".format(st.task_id, st.label, st.fitness)
                )
        ranking_blob = "".join(ranking_lines)
        for out_fname in ("output{}.txt".format(generation), "output.txt"):
            with open(os.path.join(gen_dir, out_fname), "w", encoding="utf-8") as f:
                f.write(ranking_blob)

        # Append evaluated population into per-task morphology pools M_h
        for k, t_list in enumerate(tasks_structures):
            fitnesses[k].extend(float(st.fitness) for st in t_list)
            gen_bodies_k = np.stack(
                [np.asarray(st.body, dtype=np.int64) for st in t_list], axis=0
            )
            gen_vecs_k = morph_to_vec(gen_bodies_k).float()
            gen_tasks_k = torch.zeros((len(t_list), num_tasks), dtype=torch.float32)
            gen_tasks_k[:, k] = 1.0

            if k not in all_bodies:
                all_bodies[k] = gen_vecs_k
                all_tasks[k] = gen_tasks_k
            else:
                all_bodies[k] = torch.cat((all_bodies[k], gen_vecs_k), dim=0)
                all_tasks[k] = torch.cat((all_tasks[k], gen_tasks_k), dim=0)

        # =====================================================================
        # Step 3 (Algorithm 1 & 2): Update VAE via Continuous Natural Selection
        # =====================================================================
        pool_size = len(fitnesses[0])
        sample_size = min(pool_size, max_sample_size)
        sample_probs = {
            k: compute_selection_probabilities(fitnesses[k], tau=tau)
            for k in range(num_tasks)
        }

        num_iters_vae = compute_vae_update_steps(
            generation, generations, low=num_iters_low, up=num_iters_up
        )
        print(
            "Generation {}/{} complete ({} evals/task). Updating MorphVAE ({} steps, n_t={})...".format(
                generation + 1, generations, pool_size, num_iters_vae, sample_size
            )
        )

        loss_lines: List[str] = []
        for step in range(num_iters_vae):
            batch_bodies = []
            batch_tasks = []
            for k in range(num_tasks):
                k_pool_len = len(fitnesses[k])
                sample_ids = np.random.choice(
                    k_pool_len, size=sample_size, replace=True, p=sample_probs[k]
                )
                batch_bodies.append(all_bodies[k][sample_ids, :])
                batch_tasks.append(all_tasks[k][sample_ids, :])

            sample_bodies_t = torch.cat(batch_bodies, dim=0)
            sample_tasks_t = torch.cat(batch_tasks, dim=0)

            optimizer_model.zero_grad()
            loss = elbo.differentiable_loss(
                model.model, model.guide, sample_bodies_t, sample_tasks_t
            )
            loss_val = float(loss.detach().cpu().item())
            loss.backward()
            optimizer_model.step()
            loss_lines.append(
                "{}\t\t{}\t\tloss\t\t{:.6f}\n".format(generation, step, loss_val)
            )

        with open(vae_loss_path, "a", encoding="utf-8") as f:
            f.writelines(loss_lines)

        ckpt_path = os.path.join(gen_dir, "vae_checkpoint.pt")
        torch.save(
            {
                "generation": generation,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer_model.state_dict(),
                "tasks": env_tasks,
                "width": width,
            },
            ckpt_path,
        )

        if len(fitnesses[0]) >= max_evaluations:
            print("Reached target {} evaluations per task.".format(len(fitnesses[0])))
            break

    summary: Dict[str, Any] = {
        "experiment_name": experiment_name,
        "variant": getattr(args, "variant", "H"),
        "tasks": {},
    }
    for k, t_name in task_id_name_mapper.items():
        best_f = float(np.max(fitnesses[k])) if fitnesses[k] else None
        med_f = float(np.median(fitnesses[k])) if fitnesses[k] else None
        summary["tasks"][t_name] = {
            "num_evaluations": len(fitnesses[k]),
            "best_fitness": best_f,
            "median_fitness": med_f,
        }

    with open(os.path.join(home_path, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    try:
        torch.multiprocessing.set_start_method("spawn")
    except RuntimeError:
        pass

    cli_args = get_args()
    random.seed(cli_args.seed)
    np.random.seed(cli_args.seed)
    torch.manual_seed(cli_args.seed)
    pyro.set_rng_seed(cli_args.seed)

    exp_name = cli_args.experiment_name or "MorphVAE-{}_seed{}_{}".format(
        cli_args.variant,
        cli_args.seed,
        time.strftime("%Y-%m-%d-%H_%M_%S", time.localtime()),
    )
    run_vae(
        experiment_name=exp_name,
        structure_shape=(cli_args.width, cli_args.width),
        pop_size=cli_args.pop_size,
        max_evaluations=cli_args.max_evaluations,
        train_iters=cli_args.train_iters,
        num_cores=cli_args.num_cores,
        args=cli_args,
        generations=cli_args.generations,
    )
