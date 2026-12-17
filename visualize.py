"""
Rollout evaluation and GIF visualization utility for evolved MorphVAE robots.

Automatically locates the top-performing morphology (`task-{k}_struct-{label}.npz`)
and trained PPO controller (`task-{k}_robot-{label}_controller.pt`) for a chosen
task in `saved_data/<experiment>`.

Example usage:
  python visualize.py --exp-dir saved_data/MorphVAE-H_seed0 --task Carrier-v0 --no-render
  xvfb-run -a python visualize.py --exp-dir saved_data/MorphVAE-H_seed0 --task Climber-v0 --out-gif climber.gif
"""

import argparse
import json
import os
import sys
from typing import List, Optional, Tuple

import numpy as np
import torch

_ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
for _ext in (
    _ROOT_DIR,
    os.path.join(_ROOT_DIR, "externals", "pytorch_a2c_ppo_acktr_gail"),
    os.path.abspath(os.path.join(_ROOT_DIR, "..", "externals", "pytorch_a2c_ppo_acktr_gail")),
):
    if os.path.isdir(_ext) and _ext not in sys.path:
        sys.path.insert(0, _ext)

import evogym.envs  # noqa: F401
from evogym.utils import get_full_connectivity

from ppo.arguments import DEFAULT_BENCHMARK_TASKS
from ppo.envs import make_vec_envs
from ppo.utils import get_vec_normalize


def _load_controller(ctrl_path: str):
    try:
        return torch.load(ctrl_path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(ctrl_path, map_location="cpu")


def _read_experiment_tasks(exp_dir: str) -> List[str]:
    meta_json = os.path.join(exp_dir, "metadata.json")
    if os.path.isfile(meta_json):
        with open(meta_json, "r", encoding="utf-8") as f:
            tasks = json.load(f).get("tasks")
            if isinstance(tasks, list) and tasks:
                return list(tasks)
    meta_txt = os.path.join(exp_dir, "metadata.txt")
    if os.path.isfile(meta_txt):
        with open(meta_txt, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("TASKS:"):
                    parsed = ln.split(":", 1)[1].strip().split()
                    if parsed:
                        return parsed
    return list(DEFAULT_BENCHMARK_TASKS)


def _resolve_best_for_task(
    exp_dir: str,
    task_id: int,
    generation: Optional[int] = None,
    label: Optional[str] = None,
) -> Tuple[str, str, int, str, float]:
    if generation is not None:
        gens = [int(generation)]
    else:
        gens = sorted(
            int(d.split("_", 1)[1])
            for d in os.listdir(exp_dir)
            if d.startswith("generation_") and d.split("_", 1)[1].isdigit()
        )

    best_match: Optional[Tuple[str, str, int, str, float]] = None
    for g in gens:
        gdir = os.path.join(exp_dir, "generation_{}".format(g))
        out_path = os.path.join(gdir, "output{}.txt".format(g))
        if not os.path.isfile(out_path):
            out_path = os.path.join(gdir, "output.txt")
        if not os.path.isfile(out_path):
            continue
        with open(out_path, "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.strip().split()
                if len(parts) < 3:
                    continue
                t_id, lbl, fit = int(parts[0]), parts[1], float(parts[2])
                if t_id != task_id:
                    continue
                if label is not None and lbl != str(label):
                    continue
                body_p = os.path.join(
                    gdir, "structure", "task-{}_struct-{}.npz".format(t_id, lbl)
                )
                ctrl_p = os.path.join(
                    gdir, "controller", "task-{}_robot-{}_controller.pt".format(t_id, lbl)
                )
                if os.path.isfile(body_p) and os.path.isfile(ctrl_p):
                    if best_match is None or fit >= best_match[4]:
                        best_match = (body_p, ctrl_p, g, lbl, fit)
                if label is not None and best_match is not None:
                    return best_match

    if best_match is None:
        raise FileNotFoundError(
            "No matching structure/controller found for task_id={} in {}".format(
                task_id, exp_dir
            )
        )
    return best_match


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Visualize or verify evolved MorphVAE robots")
    parser.add_argument("--exp-dir", type=str, default=None, help="path to saved_data/<experiment>")
    parser.add_argument("--task", type=str, default=None, help="EvoGym task name (e.g. Carrier-v0)")
    parser.add_argument("--task-id", type=int, default=None, help="0-indexed task ID in experiment")
    parser.add_argument("--generation", type=int, default=None, help="0-indexed generation")
    parser.add_argument("--label", type=str, default=None, help="robot label (e.g. 0vae)")
    parser.add_argument("--body", type=str, default=None, help="direct path to structure .npz")
    parser.add_argument("--ctrl", type=str, default=None, help="direct path to controller .pt")
    parser.add_argument("--seed", type=int, default=0, help="evaluation seed (default: 0)")
    parser.add_argument("--out-gif", type=str, default=None, help="output GIF path")
    parser.add_argument("--resolution", type=str, default="800x400")
    parser.add_argument("--fps", type=int, default=50)
    parser.add_argument("--screen", action="store_true", default=False)
    parser.add_argument("--no-render", action="store_true", default=False)
    parser.add_argument("--stochastic", action="store_true", default=False)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    if args.body and args.ctrl:
        if not args.task:
            raise ValueError("--task is required when passing --body and --ctrl directly.")
        env_name = args.task
        body_path, ctrl_path = args.body, args.ctrl
    elif args.exp_dir:
        tasks = _read_experiment_tasks(args.exp_dir)
        if args.task_id is not None:
            t_id = int(args.task_id)
            env_name = args.task or tasks[t_id]
        elif args.task is not None:
            if args.task not in tasks:
                raise ValueError(
                    "Task '{}' not in experiment tasks: {}".format(args.task, tasks)
                )
            t_id = tasks.index(args.task)
            env_name = args.task
        else:
            t_id = 0
            env_name = tasks[0]

        body_path, ctrl_path, gen, lbl, fit = _resolve_best_for_task(
            args.exp_dir,
            task_id=t_id,
            generation=args.generation,
            label=args.label,
        )
        print(
            "Selected task {} ({}) | generation {} | robot {} (recorded fitness {:.4f})".format(
                t_id, env_name, gen, lbl, fit
            )
        )
    else:
        raise ValueError("Provide either --exp-dir or both --body and --ctrl.")

    z = np.load(body_path)
    body = np.asarray(z[z.files[0]], dtype=np.int64)
    conn = z[z.files[1]] if len(z.files) > 1 else get_full_connectivity(body)
    print("Morphology:\n{}".format(body))

    env = make_vec_envs(
        env_name, (body, conn), args.seed + 1, 1, None, None, "cpu", True
    )
    try:
        render_img = args.out_gif is not None and not args.no_render
        render_screen = args.screen and not args.no_render
        if render_img or render_screen:
            w, h = [int(x) for x in args.resolution.lower().split("x")]
            try:
                env.get_attr("default_viewer", indices=None)[0].set_resolution((w, h))
            except Exception:
                pass

        actor_critic, obs_rms = _load_controller(ctrl_path)
        vec_norm = get_vec_normalize(env)
        if vec_norm is not None:
            vec_norm.eval()
            vec_norm.obs_rms = obs_rms

        rhs = torch.zeros(1, actor_critic.recurrent_hidden_state_size)
        masks = torch.zeros(1, 1)
        obs = env.reset()

        frames = []
        if render_img:
            frames.append(env.render(mode="img"))
        elif render_screen:
            env.render(mode="screen")

        done = False
        steps = 0
        raw_sum = 0.0
        ep_r = None
        while not done:
            with torch.no_grad():
                _, action, _, rhs = actor_critic.act(
                    obs, rhs, masks, deterministic=not args.stochastic
                )
            obs, reward, done_arr, infos = env.step(action)
            done = bool(done_arr[0])
            steps += 1
            raw_sum += float(reward[0][0])
            if "episode" in infos[0]:
                ep_r = float(infos[0]["episode"]["r"])
            if not done:
                if render_img:
                    frames.append(env.render(mode="img"))
                elif render_screen:
                    env.render(mode="screen")
            masks.fill_(0.0 if done else 1.0)

        final_r = ep_r if ep_r is not None else raw_sum
        print(
            "Rollout completed in {} steps | Cumulative episode reward: {:.4f}".format(
                steps, final_r
            )
        )
        if render_img and frames and args.out_gif:
            import imageio

            parent = os.path.dirname(os.path.abspath(args.out_gif))
            if parent:
                os.makedirs(parent, exist_ok=True)
            imageio.mimsave(args.out_gif, frames, fps=args.fps)
            print("Saved GIF ({} frames) to {}".format(len(frames), args.out_gif))
    finally:
        env.close()


if __name__ == "__main__":
    main()
