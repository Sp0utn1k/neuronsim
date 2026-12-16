"""Solvers for neuron simulation framework."""

ONE_OVER_SIX = 1 / 6


def __euler_step(deriv_fn, state, dt, *args):
    d_state = deriv_fn(state, *args)
    return state + dt * d_state


def __rk2_step(deriv_fn, state, dt, *args):
    k1 = deriv_fn(state, *args)
    mid_state = state + 0.5 * dt * k1
    k2 = deriv_fn(mid_state, *args)
    return state + dt * k2


def __rk4_step(deriv_fn, state, dt, *args):
    k1 = deriv_fn(state, *args)
    mid_state1 = state + 0.5 * dt * k1
    k2 = deriv_fn(mid_state1, *args)
    mid_state2 = state + 0.5 * dt * k2
    k3 = deriv_fn(mid_state2, *args)
    mid_state3 = state + dt * k3
    k4 = deriv_fn(mid_state3, *args)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) * ONE_OVER_SIX


SOLVER_REGISTRY = {"euler": __euler_step, "rk2": __rk2_step, "rk4": __rk4_step}


def get_solver(solver):
    if callable(solver):
        return solver
    if solver not in SOLVER_REGISTRY:
        avail_sol = list(SOLVER_REGISTRY.keys())
        raise ValueError(f"Unknown solver '{solver}'. Available: {avail_sol}")
    return SOLVER_REGISTRY[solver]
