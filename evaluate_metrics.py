"""
Evaluation Metrics & Post-Experiment Analytics for MorphVAE
(Section 4.4, Figure 3, Figure 5, Figure 6, and Technical Appendices D, G, H
of Song et al., AAAI 2024).

Computes per task:
  1. Maximal Fitness Curve over evaluations `1 .. M` (Figure 3).
  2. Generation-wise Median Fitness & Overall Fitness Distribution quartiles (Figure 5 & Appendix H).
  3. Morphological Diversity over the top-`k%` robot designs (`k = 10, 5`, Figure 6 & Appendix D):
       diversity = (1 / n) * sum_{j=1}^{5*w^2} sum_{i=1}^{n} (x_tilde_{ij} - mean_j)^2
  4. Optional Wilcoxon Rank Sum significance test between a reference method and baselines (Appendix G).
"""

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from evogym import hashable

from MorphVAE.vec2morph import compute_onehot_variance_diversity
from ppo.arguments import DEFAULT_BENCHMARK_TASKS


def load_multitask_evaluations(
    exp_dir: str,
    fallback_tasks: Sequence[str] = DEFAULT_BENCHMARK_TASKS,
) -> Dict[str, List[Tuple[int, np.ndarray, float]]]:
    """
    Load per-task `(generation, body, fitness)` evaluations from a MorphVAE
    experiment directory (supporting both `history.jsonl` and legacy `output{g}.txt`).
    """
    if not os.path.isdir(exp_dir):
        raise FileNotFoundError("Experiment directory not found: {}".format(exp_dir))

    task_names = list(fallback_tasks)
    meta_json = os.path.join(exp_dir, "metadata.json")
    meta_txt = os.path.join(exp_dir, "metadata.txt")
    if os.path.isfile(meta_json):
        with open(meta_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
            if "tasks" in meta and isinstance(meta["tasks"], list):
                task_names = list(meta["tasks"])
    elif os.path.isfile(meta_txt):
        with open(meta_txt, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("TASKS:"):
                    parsed = ln.split(":", 1)[1].strip().split()
                    if parsed:
                        task_names = parsed

    per_task: Dict[str, List[Tuple[int, np.ndarray, float]]] = {
        t: [] for t in task_names
    }

    history_path = os.path.join(exp_dir, "history.jsonl")
    if os.path.isfile(history_path):
        with open(history_path, "r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                rec = json.loads(ln)
                t_name = rec.get("task_name")
                if not t_name:
                    t_id = int(rec["task_id"])
                    t_name = (
                        task_names[t_id]
                        if t_id < len(task_names)
                        else "task_{}".format(t_id)
                    )
                per_task.setdefault(t_name, []).append(
                    (
                        int(rec["generation"]),
                        np.asarray(rec["body"], dtype=np.int64),
                        float(rec["fitness"]),
                    )
                )
        if any(per_task.values()):
            return per_task

    # Legacy `generation_g/output{g}.txt` reader
    gen_dirs: List[Tuple[int, str]] = []
    for entry in os.listdir(exp_dir):
        if entry.startswith("generation_"):
            g_str = entry.split("_", 1)[1]
            if g_str.isdigit():
                gen_dirs.append((int(g_str), os.path.join(exp_dir, entry)))
    gen_dirs.sort(key=lambda item: item[0])

    for g_idx, gdir in gen_dirs:
        out_file = os.path.join(gdir, "output{}.txt".format(g_idx))
        if not os.path.isfile(out_file):
            out_file = os.path.join(gdir, "output.txt")
        struct_dir = os.path.join(gdir, "structure")
        if not (os.path.isfile(out_file) and os.path.isdir(struct_dir)):
            continue
        with open(out_file, "r", encoding="utf-8") as f:
            for ln in f:
                parts = ln.strip().split()
                if len(parts) < 3:
                    continue
                t_id, lbl, fit = int(parts[0]), parts[1], float(parts[2])
                t_name = (
                    task_names[t_id]
                    if t_id < len(task_names)
                    else "task_{}".format(t_id)
                )
                npz_path = os.path.join(
                    struct_dir, "task-{}_struct-{}.npz".format(t_id, lbl)
                )
                if not os.path.isfile(npz_path):
                    continue
                z = np.load(npz_path)
                body = np.asarray(z[z.files[0]], dtype=np.int64)
                per_task.setdefault(t_name, []).append((g_idx, body, fit))

    return per_task


def compute_running_max_curve(records: Sequence[Tuple[int, np.ndarray, float]]) -> List[float]:
    curve: List[float] = []
    best = float("-inf")
    for _, _, fit in records:
        if fit > best:
            best = float(fit)
        curve.append(best)
    return curve


def compute_generation_median_curve(
    records: Sequence[Tuple[int, np.ndarray, float]]
) -> List[float]:
    by_gen: Dict[int, List[float]] = {}
    for g, _, fit in records:
        by_gen.setdefault(g, []).append(float(fit))
    return [float(np.median(by_gen[g])) for g in sorted(by_gen.keys())]


def compute_topk_diversity(
    records: Sequence[Tuple[int, np.ndarray, float]],
    fitness_threshold: float,
) -> Optional[float]:
    """
    Compute Appendix D one-hot variance diversity over distinct morphologies in `records`
    meeting or exceeding `fitness_threshold` (returns `None` when `<= 1` design qualifies).
    """
    qualifying: List[np.ndarray] = []
    seen = set()
    for _, body, fit in records:
        if fit >= fitness_threshold:
            hk = hashable(body)
            if hk not in seen:
                seen.add(hk)
                qualifying.append(body)
    return compute_onehot_variance_diversity(qualifying)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compute MorphVAE Maximal Fitness, Distribution, Diversity & Wilcoxon Metrics"
    )
    parser.add_argument(
        "--exp-dirs",
        nargs="+",
        default=None,
        help="one or more experiment directories for a single method",
    )
    parser.add_argument(
        "--method",
        action="append",
        default=None,
        metavar="NAME=DIR1,DIR2,...",
        help="named method with comma-separated run directories (repeatable for cross-method top-k%% & Wilcoxon tests)",
    )
    parser.add_argument(
        "--top-k-percent",
        type=float,
        nargs="+",
        default=[10.0, 5.0],
        help="top-k percentage thresholds for diversity evaluation (default: 10 5; Figure 6)",
    )
    parser.add_argument(
        "--reference-method",
        type=str,
        default=None,
        help="method name to compare against others via Wilcoxon Rank Sum test (Appendix G)",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        default=None,
        help="optional path to write JSON summary report",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    method_dirs: Dict[str, List[str]] = {}
    if args.method:
        for spec in args.method:
            if "=" not in spec:
                raise ValueError("--method must follow NAME=DIR1,DIR2,...")
            name, csv_dirs = spec.split("=", 1)
            method_dirs[name.strip()] = [d.strip() for d in csv_dirs.split(",") if d.strip()]
    if args.exp_dirs:
        method_dirs.setdefault("MorphVAE", []).extend(args.exp_dirs)

    if not method_dirs:
        raise ValueError("Specify --exp-dirs or --method NAME=DIR1,...")

    loaded: Dict[str, List[Dict[str, List[Tuple[int, np.ndarray, float]]]]] = {}
    all_tasks: List[str] = []
    for m_name, dirs in method_dirs.items():
        loaded[m_name] = []
        for d in dirs:
            data = load_multitask_evaluations(d)
            loaded[m_name].append(data)
            for t in data.keys():
                if t not in all_tasks and data[t]:
                    all_tasks.append(t)

    report: Dict[str, Any] = {"tasks": {}}

    for task_name in all_tasks:
        pooled_scores: List[float] = []
        method_scores_flat: Dict[str, List[float]] = {}
        for m_name, runs in loaded.items():
            method_scores_flat[m_name] = []
            for r in runs:
                for _, _, fit in r.get(task_name, []):
                    pooled_scores.append(fit)
                    method_scores_flat[m_name].append(fit)

        if not pooled_scores:
            continue

        thresholds = {
            k_pct: float(
                np.quantile(
                    np.asarray(pooled_scores, dtype=np.float64),
                    1.0 - float(k_pct) / 100.0,
                )
            )
            for k_pct in args.top_k_percent
        }

        print("=== Task: {} ({} pooled evaluations) ===".format(task_name, len(pooled_scores)))
        task_report: Dict[str, Any] = {"thresholds": thresholds, "methods": {}}

        for m_name, runs in loaded.items():
            run_maxes: List[float] = []
            run_medians: List[float] = []
            div_by_k: Dict[float, List[float]] = {k_pct: [] for k_pct in args.top_k_percent}

            for r in runs:
                recs = r.get(task_name, [])
                if not recs:
                    continue
                curve = compute_running_max_curve(recs)
                gen_med = compute_generation_median_curve(recs)
                run_maxes.append(curve[-1])
                run_medians.append(float(np.median([x[2] for x in recs])))
                for k_pct, thr in thresholds.items():
                    dv = compute_topk_diversity(recs, fitness_threshold=thr)
                    if dv is not None:
                        div_by_k[k_pct].append(dv)

            flat_arr = np.asarray(method_scores_flat[m_name], dtype=np.float64)
            m_entry: Dict[str, Any] = {
                "num_runs": len(run_maxes),
                "max_fitness_mean": float(np.mean(run_maxes)) if run_maxes else None,
                "max_fitness_std": float(np.std(run_maxes)) if run_maxes else None,
                "median_fitness": float(np.median(flat_arr)) if flat_arr.size else None,
                "q25_fitness": float(np.quantile(flat_arr, 0.25)) if flat_arr.size else None,
                "q75_fitness": float(np.quantile(flat_arr, 0.75)) if flat_arr.size else None,
                "diversity": {
                    "k={}%".format(k_pct): (
                        float(np.mean(vals)) if vals else None
                    )
                    for k_pct, vals in div_by_k.items()
                },
            }

            if (
                args.reference_method
                and args.reference_method in method_scores_flat
                and m_name != args.reference_method
                and flat_arr.size > 0
                and len(method_scores_flat[args.reference_method]) > 0
            ):
                from scipy.stats import ranksums

                stat, pval = ranksums(
                    method_scores_flat[args.reference_method], flat_arr
                )
                m_entry["wilcoxon_vs_ref"] = {
                    "reference": args.reference_method,
                    "statistic": float(stat),
                    "p_value": float(pval),
                }

            task_report["methods"][m_name] = m_entry
            div_str = ", ".join(
                "{}={}".format(
                    k_key,
                    "{:.2f}".format(v) if v is not None else "N/A",
                )
                for k_key, v in m_entry["diversity"].items()
            )
            mx_str = (
                "{:.4f}".format(m_entry["max_fitness_mean"])
                if m_entry["max_fitness_mean"] is not None
                else "N/A"
            )
            md_str = (
                "{:.4f}".format(m_entry["median_fitness"])
                if m_entry["median_fitness"] is not None
                else "N/A"
            )
            print(
                "  [{m}] Max={mx} | Median={md} | Diversity({dv})".format(
                    m=m_name,
                    mx=mx_str,
                    md=md_str,
                    dv=div_str,
                )
            )

        report["tasks"][task_name] = task_report

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("\nSaved JSON metrics report to {}".format(args.out_json))


if __name__ == "__main__":
    main()
