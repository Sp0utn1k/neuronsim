import warnings
from collections.abc import Iterable

import jax
import jax.numpy as jnp

from .neurons import get_neuron_module
from .solvers import get_solver


class DenseNeuronGroup:
    def __init__(
        self,
        neuron_model,
        n_neurons=32,
        neuron_params=None,
        neuron_state=None,
        neuron_solver=None,
    ):

        self.n_neurons = n_neurons
        neuron_module = get_neuron_module(neuron_model)
        self.deriv_fn = neuron_module.deriv

        if neuron_state is not None:
            self.state = jnp.array(neuron_state)
        else:
            self.state = neuron_module.init_state(self.n)

        if neuron_params is None:
            warnings.warn(
                f"No params provided for {neuron_model} group. Using model defaults.",
                stacklevel=2,
            )
            self.params = neuron_module.init_params(self.n)
        else:
            self.params = neuron_module.Params(*neuron_params)

        if neuron_solver is None:
            neuron_solver = "euler"
            warnings.warn("No ODE solver provided. Using forward euler.", stacklevel=2)
        self.step_fn = get_solver(neuron_solver)

    def run_simulation(
        self, dt, n_steps, i_ext_seq=None, history_indices=None, update_state=True
    ):
        if isinstance(history_indices, Iterable) and not isinstance(history_indices, tuple):
            history_indices = jnp.array(history_indices)
        state, history = _run_scan(
            self.state,
            self.params,
            i_ext_seq,
            dt,
            n_steps,
            self.step_fn,
            self.deriv_fn,
            history_indices=history_indices,
        )
        if update_state:
            self.state = state
        return state, history

    @property
    def n(self):
        return self.n_neurons


@jax.jit(static_argnames=["n_steps", "step_fn", "deriv_fn"])
def _run_scan(
    state0, params, i_ext_seq, dt, n_steps, step_fn, deriv_fn, history_indices=None
):
    def scan_fn(state, i_ext):
        i = 0.0 if i_ext is None else i_ext
        next_state = step_fn(deriv_fn, state, dt, i, params)
        obs = next_state[history_indices] if history_indices is not None else None
        return next_state, obs

    return jax.lax.scan(scan_fn, state0, i_ext_seq, length=n_steps)
