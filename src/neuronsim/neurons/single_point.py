import jax
import jax.numpy as jnp

from .models import get_model
from ..solvers import get_solver

class SinglePointNeuronGroup:
    def __init__(self, 
        size: int, 
        model: str, 
        solver = "euler", 
        dt: float | None = None,
        params=None, 
        state=None):
        """Create a single point neuron group."""
        
        self.size = size
        model_mod = get_model(model)
        
        self.deriv_fn = model_mod.deriv
        self.ms_per_unit = model_mod.MS_PER_UNIT
        
        if isinstance(solver, str):
            self.step_fn = get_solver(solver)
            self.dt = dt if dt is not None else model_mod.DEFAULT_DT[solver]
        else:
            if dt is None:
                raise ValueError("dt must be provided when solver is a function.")
            self.step_fn = solver
            self.dt = dt
        
        self.state = state if state is not None else model_mod.init_state(size)
        self.params = params if params is not None else model_mod.init_params(size)
        self.t_ms = 0.0

    def run(
        self,
        num_steps: int | None = None,
        duration_ms: float | None = None,
        I_ext_seq=None,
    ):
        dt_ms = self.dt * self.ms_per_unit

        if I_ext_seq is not None:
            steps = int(I_ext_seq.shape[0])
            if duration_ms is not None or num_steps is not None:
                raise ValueError("Provide exactly one of num_steps, duration_ms, or I_ext_seq.")
        elif num_steps is not None:
            steps = num_steps
            if duration_ms is not None:
                raise ValueError("Provide exactly one of num_steps, duration_ms, or I_ext_seq.")
        elif duration_ms is not None:
            steps = int(round(duration_ms / dt_ms))
        else:
            raise ValueError("Provide num_steps, duration_ms, or I_ext_seq.")

        new_state, history = _run_scan(
            self.deriv_fn, self.step_fn, steps, self.state, self.params, I_ext_seq, self.dt
        )
        self.state = new_state

        t_ms = self.t_ms + jnp.arange(1, steps + 1) * dt_ms
        self.t_ms += steps * dt_ms

        return t_ms, history


@jax.jit(static_argnums=(0, 1, 2))
def _run_scan(deriv_fn, step_fn, num_steps, init_state, params, I_ext_seq, dt):
    def scan_body(state, i_ext):
        # Evaluated at trace time, not runtime: zero overhead
        inp = 0.0 if i_ext is None else i_ext
        next_state = step_fn(deriv_fn, state, params, inp, dt)
        return next_state, next_state.x # scan expects output as (carried_state, output_to_append)

    return jax.lax.scan(scan_body, init_state, I_ext_seq, length=num_steps)
