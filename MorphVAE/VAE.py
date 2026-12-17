"""
Task-Conditional Variational Autoencoder architecture for MorphVAE
(Section 3.2, Figure 2, Equation 1, and Technical Appendix A of Song et al., AAAI 2024).

Generative hierarchy (`task y -> latent h -> voxel x`):
    y_tilde = Embed_theta(y)
    h ~ Normal(mu_theta(y_tilde), Sigma_theta(y_tilde))
    x ~ OneHotCategorical(logits = phi_theta(h))

Approximate posterior (`q_phi(h | x, y)`):
    h ~ Normal(mu_phi(x, y_tilde), Sigma_phi(x, y_tilde))
"""

from typing import List, Optional, Tuple

import pyro
import pyro.distributions as dist
import torch
from torch import nn

from MorphVAE.custom_mlp import Exp, MLP


class VAE(nn.Module):
    """Multi-task conditional Variational Autoencoder over 2D VSR voxel grids."""

    def __init__(
        self,
        y_size: int = 6,
        x_size: int = 5,
        num_voxels: int = 5,
        hidden_layers_g: Optional[List[int]] = None,
        hidden_layers_p: Optional[List[int]] = None,
        y_emb: int = 128,
        h_emb: int = 128,
        conditional_posterior: bool = True,
        allow_broadcast: bool = False,
        use_cuda: bool = False,
    ) -> None:
        super().__init__()

        self.y_size = int(y_size)
        self.x_size = int(x_size)
        self.num_voxels = int(num_voxels)
        self.num_cells = self.x_size * self.x_size
        self.x_flat_dim = self.num_cells * self.num_voxels

        self.hidden_sizes_g = list(hidden_layers_g or [128, 128, 128])
        self.hidden_sizes_p = list(hidden_layers_p or [128, 128, 128])
        self.y_emb = int(y_emb)
        self.h_emb = int(h_emb)
        self.conditional_posterior = bool(conditional_posterior)
        self.allow_broadcast = bool(allow_broadcast)
        self.use_cuda = bool(use_cuda) and torch.cuda.is_available()

        self.setup_networks()

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def setup_networks(self) -> None:
        # Trainable task embedding layer: one-hot task vector y (dim H) -> y_tilde (dim y_emb)
        self.emb_y = nn.Linear(self.y_size, self.y_emb, bias=False)
        nn.init.normal_(self.emb_y.weight, mean=0.0, std=0.1)

        # Generative prior p_theta(h | y): y_tilde -> (mu_theta, sigma_theta)
        self.decoder_h = MLP(
            [self.y_emb] + self.hidden_sizes_g + [[self.h_emb, self.h_emb]],
            activation=nn.ReLU,
            output_activation=[None, Exp],
            allow_broadcast=self.allow_broadcast,
        )

        # Generative voxel decoder p_theta(x | h): h -> (w^2 * 5) categorical logits
        self.decoder_x = MLP(
            [self.h_emb] + self.hidden_sizes_g + [self.x_flat_dim],
            activation=nn.ReLU,
            output_activation=None,
            allow_broadcast=self.allow_broadcast,
        )

        # Approximate posterior q_phi(h | x, y) (or q_phi(h | x) when conditional_posterior=False)
        enc_in = (
            [self.x_flat_dim, self.y_emb]
            if self.conditional_posterior
            else self.x_flat_dim
        )
        self.encoder_h = MLP(
            [enc_in] + self.hidden_sizes_p + [[self.h_emb, self.h_emb]],
            activation=nn.ReLU,
            output_activation=[None, Exp],
            allow_broadcast=self.allow_broadcast,
        )

        if self.use_cuda:
            self.cuda()

    def model(
        self,
        xs: Optional[torch.Tensor] = None,
        ys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pyro generative model `p_theta(x, h | y)`."""
        pyro.module("morph_vae", self)
        dev = self.device

        if xs is not None:
            xs = xs.to(device=dev, dtype=torch.float32)
            batch_size = xs.size(0)
        elif ys is not None:
            ys = ys.to(device=dev, dtype=torch.float32)
            batch_size = ys.size(0)
        else:
            batch_size = 1

        if ys is not None:
            ys = ys.to(device=dev, dtype=torch.float32)

        with pyro.plate("data", size=batch_size, dim=-1):
            alpha_prior = torch.full(
                (batch_size, self.y_size),
                1.0 / float(self.y_size),
                dtype=torch.float32,
                device=dev,
            )
            ys_sample = pyro.sample(
                "y",
                dist.OneHotCategorical(probs=alpha_prior),
                obs=ys,
            )
            ys_emb = self.emb_y(ys_sample)

            loc, scale = self.decoder_h(ys_emb)
            hs_emb = pyro.sample("h", dist.Normal(loc, scale).to_event(1))

            xs_logits = self.decoder_x(hs_emb)
            obs_xs = (
                xs.reshape(batch_size, self.num_cells, self.num_voxels)
                if xs is not None
                else None
            )
            xs_sample = pyro.sample(
                "xs",
                dist.OneHotCategorical(
                    logits=xs_logits.reshape(
                        batch_size, self.num_cells, self.num_voxels
                    )
                ).to_event(1),
                obs=obs_xs,
            )

        return (
            xs_sample.reshape(batch_size, self.x_flat_dim),
            ys_sample,
            hs_emb,
            xs_logits,
        )

    def guide(
        self,
        xs: torch.Tensor,
        ys: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Pyro variational guide `q_phi(h | x, y)`."""
        pyro.module("morph_vae", self)
        dev = self.device
        xs = xs.to(device=dev, dtype=torch.float32)
        batch_size = xs.size(0)

        if ys is not None:
            ys = ys.to(device=dev, dtype=torch.float32)

        with pyro.plate("data", size=batch_size, dim=-1):
            if self.conditional_posterior:
                if ys is None:
                    ys = torch.full(
                        (batch_size, self.y_size),
                        1.0 / float(self.y_size),
                        dtype=torch.float32,
                        device=dev,
                    )
                ys_emb = self.emb_y(ys)
                loc, scale = self.encoder_h([xs, ys_emb])
            else:
                loc, scale = self.encoder_h(xs)
            hs_emb = pyro.sample("h", dist.Normal(loc, scale).to_event(1))

        return xs.reshape(-1, self.x_flat_dim), ys, hs_emb

    @torch.no_grad()
    def propose_for_task(
        self,
        task_id: int,
        num_samples: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample `num_samples` flattened one-hot morphologies and latent vectors `h`
        conditioned on `task_id` without tracking gradients.
        """
        ys = torch.zeros(
            (num_samples, self.y_size), dtype=torch.float32, device=self.device
        )
        ys[:, int(task_id)] = 1.0
        xs_vec, _, hs_emb, _ = self.model(xs=None, ys=ys)
        return xs_vec.detach().cpu(), hs_emb.detach().cpu()

    @torch.no_grad()
    def infer_latent(
        self,
        xs_vec: torch.Tensor,
        task_id: int,
    ) -> torch.Tensor:
        """Infer posterior latent sample `h ~ q_phi(h | x, y)` for externally sampled robots."""
        batch = xs_vec.size(0)
        ys = torch.zeros(
            (batch, self.y_size), dtype=torch.float32, device=self.device
        )
        ys[:, int(task_id)] = 1.0
        _, _, hs_emb = self.guide(xs=xs_vec, ys=ys)
        return hs_emb.detach().cpu()
