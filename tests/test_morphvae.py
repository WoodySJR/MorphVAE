"""
Unit and end-to-end integration tests for the refactored MorphVAE codebase.
"""

import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pyro
from pyro.infer import Trace_ELBO
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from MorphVAE.MorphVAE import (
    compute_exploration_quota,
    compute_selection_probabilities,
    compute_vae_update_steps,
    run_vae,
)
from MorphVAE.VAE import VAE
from MorphVAE.vec2morph import (
    compute_onehot_variance_diversity,
    morph_to_vec,
    operator,
    vec_to_morph,
)
from evaluate_metrics import (
    compute_generation_median_curve,
    compute_running_max_curve,
    compute_topk_diversity,
    load_multitask_evaluations,
)
from ppo.arguments import get_args


class TestVAEAndMathematics(unittest.TestCase):
    def test_vae_arbitrary_task_count_and_elbo_step(self):
        pyro.clear_param_store()
        # Test 6 tasks (which previously crashed on hardcoded `MLP([3, 128])`!)
        model = VAE(
            y_size=6,
            x_size=5,
            hidden_layers_g=[64, 64],
            hidden_layers_p=[64, 64],
            y_emb=32,
            h_emb=32,
            conditional_posterior=True,
        )
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.95, 0.999))
        elbo = Trace_ELBO()

        # Propose designs for task 5
        xs_vec, hs_vec = model.propose_for_task(task_id=5, num_samples=8)
        self.assertEqual(tuple(xs_vec.shape), (8, 125))
        self.assertEqual(tuple(hs_vec.shape), (8, 32))

        decoded = vec_to_morph(xs_vec, operator(5), width=5)
        self.assertEqual(tuple(decoded.shape), (8, 5, 5))
        re_encoded = morph_to_vec(decoded)
        torch.testing.assert_close(xs_vec, re_encoded)

        # Single ELBO optimization step across 6 tasks
        ys = torch.zeros((8, 6), dtype=torch.float32)
        ys[:, 5] = 1.0
        loss1 = elbo.differentiable_loss(model.model, model.guide, xs_vec, ys)
        self.assertTrue(torch.isfinite(loss1).item())
        loss1.backward()
        opt.step()
        # Verify Adam momentum state persists across steps
        self.assertGreater(len(opt.state), 0)

    def test_continuous_natural_selection_and_schedules(self):
        # Equation (2): higher tau increases probability concentration on top design,
        # and extreme values do not overflow to NaN
        fits = [-50.0, 0.0, 10.0, 200.0]
        p_low = compute_selection_probabilities(fits, tau=0.7)
        p_high = compute_selection_probabilities(fits, tau=1.5)
        self.assertAlmostEqual(float(np.sum(p_low)), 1.0, places=6)
        self.assertAlmostEqual(float(np.sum(p_high)), 1.0, places=6)
        self.assertGreaterEqual(p_high[-1], p_low[-1])

        # Schedule m_t: 50 -> 250 across 40 generations, and safe when T=1
        self.assertEqual(compute_vae_update_steps(0, 40, 50, 250), 50)
        self.assertEqual(compute_vae_update_steps(39, 40, 50, 250), 250)
        self.assertEqual(compute_vae_update_steps(0, 1, 50, 250), 50)

        # Exploration quota beta_t: 50% -> 0% across 40 generations
        self.assertEqual(compute_exploration_quota(25, 0, 40, 0.5), 13)
        self.assertEqual(compute_exploration_quota(25, 39, 40, 0.5), 0)
        self.assertEqual(compute_exploration_quota(25, 5, 40, 0.0), 0)

    def test_appendix_d_onehot_variance_diversity(self):
        # Two identical designs -> variance = 0.0
        b1 = np.zeros((5, 5), dtype=np.int64)
        b1[:, 0] = 3
        self.assertAlmostEqual(compute_onehot_variance_diversity([b1, b1.copy()]), 0.0)

        # Two completely disjoint voxel-type grids -> each of 25 cells has two active dims with var 0.25 -> 25 * 0.5 = 12.5
        b2 = np.ones((5, 5), dtype=np.int64) * 4
        self.assertAlmostEqual(compute_onehot_variance_diversity([b1, b2]), 12.5)
        self.assertIsNone(compute_onehot_variance_diversity([b1]))


class TestEndToEndVariantsAndResume(unittest.TestCase):
    def test_morphvae_b_multitask_and_resume(self):
        def fake_ppo(idd, args, env_name, structure, tc, saving_convention, **kwargs):
            os.makedirs(saving_convention[0], exist_ok=True)
            ckpt = os.path.join(
                saving_convention[0],
                "task-{}_robot-{}_controller.pt".format(
                    structure.task_id, saving_convention[1]
                ),
            )
            torch.save({"dummy_ctrl": str(saving_convention[1])}, ckpt)
            return float(np.sum(structure.body == 3) + 0.5 * structure.task_id)

        with tempfile.TemporaryDirectory() as tmpdir:
            args = get_args(
                [
                    "--variant",
                    "B",
                    "--tasks",
                    "Walker-v0",
                    "Climber-v0",
                    "Carrier-v0",
                    "Pusher-v0",
                    "--pop-size",
                    "4",
                    "--generations",
                    "2",
                    "--max-evaluations",
                    "8",
                    "--train-iters",
                    "2",
                    "--num-cores",
                    "2",
                    "--num-iters-vae-low",
                    "3",
                    "--num-iters-vae-up",
                    "5",
                    "--hidden-layers",
                    "32",
                    "32",
                    "--y-emb",
                    "16",
                    "--h-emb",
                    "16",
                    "--save-root",
                    tmpdir,
                    "--seed",
                    "11",
                ]
            )
            self.assertAlmostEqual(args.tau, 0.7)
            self.assertAlmostEqual(args.explore_rate, 0.5)
            self.assertAlmostEqual(args.sim_thr, 0.75)

            with mock.patch("MorphVAE.MorphVAE.run_ppo", side_effect=fake_ppo):
                summary = run_vae(
                    experiment_name="test_mvae_b",
                    structure_shape=(5, 5),
                    pop_size=4,
                    max_evaluations=8,
                    train_iters=2,
                    num_cores=2,
                    args=args,
                    generations=2,
                )

            self.assertEqual(len(summary["tasks"]), 4)
            for t_info in summary["tasks"].values():
                self.assertEqual(t_info["num_evaluations"], 8)

            exp_dir = os.path.join(tmpdir, "saved_data", "test_mvae_b")
            self.assertTrue(
                os.path.isfile(os.path.join(exp_dir, "generation_1", "vae_checkpoint.pt"))
            )

            # Resume from generation 2 to generation 3 (12 total evaluations/task)
            args_res = get_args(
                [
                    "--variant",
                    "B",
                    "--tasks",
                    "Walker-v0",
                    "Climber-v0",
                    "Carrier-v0",
                    "Pusher-v0",
                    "--pop-size",
                    "4",
                    "--generations",
                    "3",
                    "--max-evaluations",
                    "12",
                    "--train-iters",
                    "2",
                    "--num-cores",
                    "2",
                    "--num-iters-vae-low",
                    "3",
                    "--num-iters-vae-up",
                    "5",
                    "--hidden-layers",
                    "32",
                    "32",
                    "--y-emb",
                    "16",
                    "--h-emb",
                    "16",
                    "--resume-gen",
                    "2",
                    "--save-root",
                    tmpdir,
                ]
            )
            with mock.patch("MorphVAE.MorphVAE.run_ppo", side_effect=fake_ppo):
                summary2 = run_vae(
                    experiment_name="test_mvae_b",
                    structure_shape=(5, 5),
                    pop_size=4,
                    max_evaluations=12,
                    train_iters=2,
                    num_cores=2,
                    args=args_res,
                    generations=3,
                )
            for t_info in summary2["tasks"].values():
                self.assertEqual(t_info["num_evaluations"], 12)

            loaded = load_multitask_evaluations(exp_dir)
            self.assertEqual(len(loaded["Walker-v0"]), 12)
            curve = compute_running_max_curve(loaded["Walker-v0"])
            self.assertEqual(curve, sorted(curve))
            med_curve = compute_generation_median_curve(loaded["Walker-v0"])
            self.assertEqual(len(med_curve), 3)
            div = compute_topk_diversity(loaded["Walker-v0"], fitness_threshold=-1e9)
            self.assertIsNotNone(div)


if __name__ == "__main__":
    unittest.main()
