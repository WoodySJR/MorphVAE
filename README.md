# MorphVAE: Advancing Morphological Design of Voxel-Based Soft Robots with Variational Autoencoders

[![Conference](https://img.shields.io/badge/AAAI-2024-1f6feb.svg)](https://ojs.aaai.org/index.php/AAAI/article/view/28904)
[![DOI](https://img.shields.io/badge/DOI-10.1609%2Faaai.v38i9.28904-8c1b13.svg)](https://doi.org/10.1609/aaai.v38i9.28904)
[![Benchmark](https://img.shields.io/badge/Benchmark-EvoGym%20v1.0.0-2ea44f.svg)](https://evolutiongym.github.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official PyTorch, Pyro & Evolution Gym implementation of the **AAAI 2024** paper:

> **MorphVAE: Advancing Morphological Design of Voxel-Based Soft Robots with Variational Autoencoders**  
> Junru Song\*, Yang Yang\*, Wei Peng, Weien Zhou, Feifei Wang†, Wen Yao†  
> *Proceedings of the AAAI Conference on Artificial Intelligence, Vol. 38, No. 9, pp. 10368–10376, 2024*  
> [[AAAI Proceedings]](https://ojs.aaai.org/index.php/AAAI/article/view/28904) [[Paper PDF]](docs/paper.pdf) [[Technical Appendix]](docs/supplementary_materials.pdf) [[Additional Surrogate Baselines]](docs/additional_baselines.pdf)

---

## Overview

<p align="center">
  <img src="assets/architecture.png" alt="MorphVAE Generative Architecture and Co-Design Loop" width="98%"/>
</p>

> **Figure 1 (Paper Fig. 2):** Overall architecture of **MorphVAE**. A task-conditional Variational Autoencoder models the three-level generative hierarchy $\text{task } y \to \text{task embedding } \tilde{y} \to \text{Gaussian latent } h \to \text{voxel grid } x$, coupled with **Continuous Natural Selection** and **Exploration–Exploitation Rebalancing** across multiple soft-robot co-design tasks in Evolution Gym.

<p align="center">
  <img src="assets/task_overlap_tsne.png" alt="t-SNE Overlap of High-Performing Designs Across Six Tasks" width="76%"/>
</p>

> **Figure 2 (Paper Fig. 1):** Motivation for multi-task generative morphology learning: t-SNE projection of top-$10\%$ high-performing robot designs reveals substantial structural overlap across diverse locomotion and manipulation tasks (`Walker-v0`, `Climber-v0`, `UpStepper-v0`, `Catcher-v0`, `Carrier-v0`, and `Pusher-v0`).

**MorphVAE** is a multi-task probabilistic generative co-design framework for free-form 2D Voxel-Based Soft Robots (VSRs):

1. **Multi-Task Conditional Morphology VAE (Section 3.2)**: Models the three-level generative hierarchy $\text{task } y \to \text{task embedding } \tilde{y} \to \text{Gaussian latent } h \to \text{voxel grid } x$, sharing structural representations across locomotion and manipulation tasks while optimizing the conditional ELBO with approximate posterior $q_\phi(h \mid x, y)$.
2. **Continuous Natural Selection (Section 3.3, Algorithm 1)**: Bootstraps the generator purely from evaluated designs without relying on conventional EA crossover/mutation operators, sampling from per-task morphology pools according to Boltzmann probabilities $P(x_i^h) \propto \exp(\tau \cdot f_i^h)$ with a linearly increasing update schedule $m_t \in [50, 250]$.
3. **Exploration–Exploitation Rebalancing (Section 3.3, Algorithm 2)**: Classifies candidate designs sharing $\ge s\%$ ($s = 75$) voxels with existing archive designs as *exploitation* and novel candidates as *exploration*, linearly annealing the exploration quota $\beta_t$ from $50\%$ to $0\%$.
4. **Two Complementary Variants (Section 4.2)**:
   - **MorphVAE-H** (`--variant H`): High selection pressure ($\tau = 1.5$) for rapid convergence to high-performing morphologies.
   - **MorphVAE-B** (`--variant B`): Balanced selection pressure ($\tau = 0.7$) paired with Exploration–Exploitation Rebalancing ($\beta_1 = 0.5, s = 0.75$) for superior morphological biodiversity.

---

## Experimental Highlights

### 1. Maximal Fitness Convergence & Sample Efficiency

<p align="center">
  <img src="assets/maximal_fitness.png" alt="Maximal fitness curves across six EvoGym tasks" width="82%"/>
</p>

> **Figure 3:** Maximal fitness curves over $1000$ evaluations per task across all six benchmark environments (mean and standard deviation over 3 independent runs). Both **MorphVAE-H** and **MorphVAE-B** rapidly discover high-performing morphologies while sharing a single conditional generative model across all six tasks.

**Table 1: Wilcoxon Rank Sum Test comparing MorphVAE-H against baselines** across all evaluated designs (`statistic (p-value)`, from Technical Appendix G Table 2):

| Task | vs. GA | vs. BO | vs. CPPN-NEAT | vs. SE | vs. roboGAN |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Carrier-v0` | 15.46 ($<0.001$) | 45.80 ($<0.001$) | 37.27 ($<0.001$) | 33.82 ($<0.001$) | 35.78 ($<0.001$) |
| `Pusher-v0` | 11.23 ($<0.001$) | 42.15 ($<0.001$) | 42.33 ($<0.001$) | 33.76 ($<0.001$) | 41.02 ($<0.001$) |
| `Climber-v0` | 0.88 ($0.38$) | 23.40 ($<0.001$) | 15.90 ($<0.001$) | 9.96 ($<0.001$) | 19.19 ($<0.001$) |
| `UpStepper-v0` | 14.70 ($<0.001$) | 40.49 ($<0.001$) | 38.95 ($<0.001$) | 35.15 ($<0.001$) | 41.31 ($<0.001$) |
| `Walker-v0` | -1.93 ($0.05$) | 14.49 ($<0.001$) | 24.28 ($<0.001$) | 15.75 ($<0.001$) | 14.58 ($<0.001$) |
| `Catcher-v0` | 10.45 ($<0.001$) | 21.93 ($<0.001$) | 22.04 ($<0.001$) | 18.80 ($<0.001$) | 12.10 ($<0.001$) |

---

### 2. Fitness Distribution & Morphological Biodiversity

<p align="center">
  <img src="assets/fitness_boxplots.png" alt="Boxplots of evaluated design fitness distributions" width="80%"/>
</p>

> **Figure 4 (Paper Fig. 5):** Boxplots (median, interquartile range, and whiskers) of fitness distributions across all evaluated robot morphologies on the six tasks (`H` = **MorphVAE-H**, `B` = **MorphVAE-B**).

<p align="center">
  <img src="assets/diversity_comparison.png" alt="Morphological diversity comparison at top 10% and top 5%" width="82%"/>
</p>

> **Figure 5 (Paper Fig. 6):** Morphological diversity of top-$k\%$ ($k \in \{10, 5\}$) designs across all six tasks. **MorphVAE-B** achieves the best overall diversity ranking among high-performing designs while preserving competitive task fitness.

**Table 2: Average morphological diversity rank across all six tasks** (lower is more diverse; Section 4.5):

| Subset | GA | BO | CPPN-NEAT | SE | roboGAN | **MorphVAE-B (Ours)** | MorphVAE-H |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Top $10\%$ ($k = 10$) $\downarrow$ | 5.83 | 2.67 | 3.83 | 4.67 | 3.00 | **2.17** | 5.83 |
| Top $5\%$ ($k = 5$) $\downarrow$ | 5.00 | 2.17 | 4.17 | 5.17 | 4.50 | **1.83** | 5.17 |

---

### 3. Evolved Soft-Robot Morphologies Across Tasks

<p align="center">
  <img src="assets/evolved_morphologies.png" alt="Best evolved soft-robot morphologies across six tasks and seven algorithms" width="86%"/>
</p>

> **Figure 6 (Technical Appendix Fig. 7):** Best-performing robot morphologies and achieved fitness scores ($f$) discovered by each algorithm across all six tasks. *(Voxel color legend: **black** = rigid `1`, **gray** = soft `2`, **orange** = horizontal actuator `3`, **blue** = vertical actuator `4`, **white** = empty `0`.)*

---

## Repository Structure

```text
MorphVAE/
├── main.py                       # Main CLI entrypoint (--variant H / --variant B)
├── evaluate_metrics.py           # Maximal fitness, median/quartiles, top-k% Diversity & Wilcoxon test
├── visualize.py                  # Multi-task deterministic rollout verification & GIF exporter
├── MorphVAE/
│   ├── VAE.py                    # Task-conditional Pyro VAE architecture (Eq. 1 & Appendix A)
│   ├── MorphVAE.py               # Continuous Natural Selection & multi-task co-design loop (Alg. 1 & 2)
│   ├── custom_mlp.py             # Multi-head MLP & stabilized Exp scale modules
│   └── vec2morph.py              # One-hot morphology conversions & Appendix D variance diversity
├── ppo/                          # PPO inner-loop controller training & hyperparameters (Appendix C Table 1)
├── utils/                        # Population structures & multiprocessing evaluation pool
├── externals/                    # Bundled lightweight a2c_ppo_acktr RL policy module (MIT License)
├── assets/                       # Paper architecture diagrams & experimental result figures
├── tests/                        # Unit & end-to-end integration test suite
└── docs/                         # Paper PDF, Technical Appendix & additional baseline results
```

---

## Installation

### 1. Install Evolution Gym v1.0.0

MorphVAE is built upon **Evolution Gym v1.0.0** ([Bhatia et al., NeurIPS 2021](https://evolutiongym.github.io/)):

```bash
wget https://github.com/EvolutionGym/evogym/archive/refs/tags/1.0.0.zip -O evogym-1.0.0.zip
unzip evogym-1.0.0.zip && cd evogym-1.0.0

conda create -n morphvae python=3.8 -y
conda activate morphvae

pip install -r requirements.txt
python setup.py install
```

### 2. Install MorphVAE Dependencies

Because MorphVAE bundles its PPO policy package (`externals/pytorch_a2c_ppo_acktr_gail`), it runs standalone without modifying `evogym/examples`:

```bash
git clone https://github.com/WoodySJR/MorphVAE.git
cd MorphVAE
pip install -r requirements.txt
```

---

## Running Experiments

### 1. Benchmark Multi-Task Co-Design (Section 4.1 & 4.2)

By default, `main.py` jointly evolves morphologies across all six AAAI 2024 benchmark tasks (`Walker-v0`, `Climber-v0`, `UpStepper-v0`, `Catcher-v0`, `Carrier-v0`, `Pusher-v0`) with population size $P = 25$ for $T = 40$ generations ($1000$ evaluations per task), matching **Technical Appendix C (Table 1)**:

```bash
# MorphVAE-H (High-performance: tau = 1.5)
python main.py --variant H --seed 0

# MorphVAE-B (Biodiversity: tau = 0.7, explore_rate = 0.5, sim_thr = 0.75)
python main.py --variant B --seed 0
```

### 2. Custom Task Subsets, Parallelism, GPU & Checkpointing

```bash
# Train on a custom subset of tasks with 20 CPU worker processes and GPU VAE updates
python main.py \
    --variant H \
    --tasks Carrier-v0 Pusher-v0 Climber-v0 \
    --num-cores 20 \
    --vae-cuda \
    --seed 0

# Resume an interrupted experiment from generation G (0-indexed)
python main.py --variant H --experiment-name <EXP_NAME> --resume-gen <G>
```

---

## Evaluation Metrics & Visualization

### Compute Maximal Fitness, Fitness Distribution, Top-$k\%$ Diversity & Wilcoxon Test (Section 4.4 & Appendices D, G, H)

```bash
# Evaluate a single method across one or more seeds
python evaluate_metrics.py --exp-dirs saved_data/MorphVAE-H_seed0

# Cross-method comparison with pooled top-10% & top-5% diversity and Wilcoxon Rank Sum test
python evaluate_metrics.py \
    --method MorphVAE-H=saved_data/mvae_h_s0,saved_data/mvae_h_s1,saved_data/mvae_h_s2 \
    --method MorphVAE-B=saved_data/mvae_b_s0,saved_data/mvae_b_s1,saved_data/mvae_b_s2 \
    --top-k-percent 10 5 \
    --reference-method MorphVAE-H \
    --out-json morphvae_metrics.json
```

### Rollout Verification & GIF Export

```bash
# Headless deterministic rollout check of the best robot discovered for Climber-v0
python visualize.py --exp-dir saved_data/<EXP_NAME> --task Climber-v0 --no-render

# Export an animated GIF on a headless Linux server (requires xvfb)
xvfb-run -a python visualize.py --exp-dir saved_data/<EXP_NAME> --task Climber-v0 --out-gif climber_best.gif
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Citation

If you find MorphVAE useful in your research, please cite our AAAI 2024 paper:

```bibtex
@inproceedings{song2024morphvae,
  title     = {{MorphVAE}: Advancing Morphological Design of Voxel-Based Soft Robots with Variational Autoencoders},
  author    = {Song, Junru and Yang, Yang and Peng, Wei and Zhou, Weien and Wang, Feifei and Yao, Wen},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {38},
  number    = {9},
  pages     = {10368--10376},
  year      = {2024},
  doi       = {10.1609/aaai.v38i9.28904},
  url       = {https://ojs.aaai.org/index.php/AAAI/article/view/28904}
}
```
