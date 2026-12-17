"""
Pyro-compatible multi-layer perceptron building blocks for MorphVAE.
Adapted from Pyro's custom_mlp utilities (Apache-2.0 License).
"""

from inspect import isclass

import torch
import torch.nn as nn
from pyro.distributions.util import broadcast_shape


class Exp(nn.Module):
    """Numerically stabilized exponential output activation for positive scale parameters."""

    def __init__(self, min_log_val: float = -10.0, max_log_val: float = 10.0) -> None:
        super().__init__()
        self.min_log_val = float(min_log_val)
        self.max_log_val = float(max_log_val)

    def forward(self, val: torch.Tensor) -> torch.Tensor:
        return torch.exp(torch.clamp(val, min=self.min_log_val, max=self.max_log_val))


class ConcatModule(nn.Module):
    """Concatenate multiple tensor arguments along the last dimension with optional broadcasting."""

    def __init__(self, allow_broadcast: bool = False) -> None:
        super().__init__()
        self.allow_broadcast = allow_broadcast

    def forward(self, *input_args):
        if len(input_args) == 1:
            input_args = input_args[0]

        if torch.is_tensor(input_args):
            return input_args

        if self.allow_broadcast:
            shape = broadcast_shape(*[s.shape[:-1] for s in input_args]) + (-1,)
            input_args = [s.expand(shape) for s in input_args]
        return torch.cat(list(input_args), dim=-1)


class ListOutModule(nn.ModuleList):
    """Apply multiple parallel output heads to the same hidden representation."""

    def __init__(self, modules) -> None:
        super().__init__(modules)

    def forward(self, *args, **kwargs):
        return [mm.forward(*args, **kwargs) for mm in self]


def call_nn_op(op):
    if op in (nn.Softmax, nn.LogSoftmax):
        return op(dim=-1)
    return op()


class MLP(nn.Module):
    """Configurable multi-head Multi-Layer Perceptron."""

    def __init__(
        self,
        mlp_sizes,
        activation=nn.ReLU,
        output_activation=None,
        post_layer_fct=lambda layer_ix, total_layers, layer: None,
        post_act_fct=lambda layer_ix, total_layers, layer: None,
        allow_broadcast: bool = False,
        use_cuda: bool = False,
    ) -> None:
        super().__init__()

        assert len(mlp_sizes) >= 2, "Must have input and output layer sizes defined"
        input_size, hidden_sizes, output_size = (
            mlp_sizes[0],
            mlp_sizes[1:-1],
            mlp_sizes[-1],
        )
        assert isinstance(
            input_size, (int, list, tuple)
        ), "input_size must be int, list, or tuple"

        last_layer_size = input_size if isinstance(input_size, int) else sum(input_size)
        all_modules = [ConcatModule(allow_broadcast)]

        for layer_ix, layer_size in enumerate(hidden_sizes):
            assert isinstance(layer_size, int), "Hidden layer sizes must be ints"
            cur_linear_layer = nn.Linear(last_layer_size, layer_size)
            cur_linear_layer.weight.data.normal_(0.0, 0.02)
            cur_linear_layer.bias.data.zero_()
            all_modules.append(cur_linear_layer)

            post_linear = post_layer_fct(layer_ix + 1, len(hidden_sizes), all_modules[-1])
            if post_linear is not None:
                all_modules.append(post_linear)

            all_modules.append(activation())

            post_activation = post_act_fct(
                layer_ix + 1, len(hidden_sizes), all_modules[-1]
            )
            if post_activation is not None:
                all_modules.append(post_activation)

            last_layer_size = layer_size

        assert isinstance(
            output_size, (int, list, tuple)
        ), "output_size must be int, list, or tuple"

        if isinstance(output_size, int):
            all_modules.append(nn.Linear(last_layer_size, output_size))
            if output_activation is not None:
                all_modules.append(
                    call_nn_op(output_activation)
                    if isclass(output_activation)
                    else output_activation
                )
        else:
            out_layers = []
            for out_ix, out_size in enumerate(output_size):
                split_layer = [nn.Linear(last_layer_size, out_size)]
                act_out_fct = (
                    output_activation
                    if not isinstance(output_activation, (list, tuple))
                    else output_activation[out_ix]
                )
                if act_out_fct:
                    split_layer.append(
                        call_nn_op(act_out_fct)
                        if isclass(act_out_fct)
                        else act_out_fct
                    )
                out_layers.append(nn.Sequential(*split_layer))
            all_modules.append(ListOutModule(out_layers))

        self.sequential_mlp = nn.Sequential(*all_modules)
        if use_cuda and torch.cuda.is_available():
            self.cuda()

    def forward(self, *args, **kwargs):
        return self.sequential_mlp.forward(*args, **kwargs)
