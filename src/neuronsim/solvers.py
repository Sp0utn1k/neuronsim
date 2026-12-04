"""Solvers for neuron simulation framework."""

import jax

def  __euler_step(deriv_fn, state, params, I_ext, dt):
    d_state = deriv_fn(state, params, I_ext)
    return jax.tree_util.tree_map(lambda s, ds: s + dt * ds, state, d_state)

def __rk2_step(deriv_fn, state, params, I_ext, dt):
    k1 = deriv_fn(state, params, I_ext)
    mid_state = jax.tree_util.tree_map(lambda s, k: s + 0.5 * dt * k, state, k1)
    k2 = deriv_fn(mid_state, params, I_ext)
    return jax.tree_util.tree_map(lambda s, k: s + dt * k, state, k2)

def __rk4_step(deriv_fn, state, params, I_ext, dt):
    k1 = deriv_fn(state, params, I_ext)
    mid_state1 = jax.tree_util.tree_map(lambda s, k: s + 0.5 * dt * k, state, k1)
    k2 = deriv_fn(mid_state1, params, I_ext)
    mid_state2 = jax.tree_util.tree_map(lambda s, k: s + 0.5 * dt * k, state, k2)
    k3 = deriv_fn(mid_state2, params, I_ext)
    mid_state3 = jax.tree_util.tree_map(lambda s, k: s + dt * k, state, k3)
    k4 = deriv_fn(mid_state3, params, I_ext)
    return jax.tree_util.tree_map(
        lambda s, k1, k2, k3, k4: s + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6, state, k1, k2, k3, k4
        )

SOLVER_REGISTRY = {
    "euler": __euler_step,
    "rk2": __rk2_step,
    "rk4": __rk4_step
}

def get_solver(solver):
    if callable(solver):
        return solver
    if solver not in SOLVER_REGISTRY:
        raise ValueError(f"Unknown solver '{solver}'. Available: {list(SOLVER_REGISTRY.keys())}")
    return SOLVER_REGISTRY[solver]
