"""
Cubic 2D ODE neuron model definition
equations:
dx/dt = a_x * x^3 + b_x * x^2 + c_x * x + d_x - y
dy/dt = (b_y * x^2 + c_y * x - y) * k_y
"""

from typing import NamedTuple
import jax.numpy as jnp

# Default integration step (in model time units) per solver
DEFAULT_DT = {
    "euler": 0.05,
    "rk2": 0.1,
    "rk4": 0.2,
}

# Conversion factor: 1 model time unit = X milliseconds
MS_PER_UNIT = 1.0

class State(NamedTuple):
    x: jnp.ndarray
    y: jnp.ndarray

class Params(NamedTuple):
    a_x: jnp.ndarray
    b_x: jnp.ndarray
    c_x: jnp.ndarray
    d_x: jnp.ndarray
    b_y: jnp.ndarray
    c_y: jnp.ndarray
    k_y: jnp.ndarray

def init_state(n: int) -> State:
    return State(x=jnp.zeros(n), y=jnp.zeros(n))

def init_params(n: int) -> Params:
    return Params(
        a_x=jnp.full(n, -1.0),
        b_x=jnp.zeros(n),
        c_x=jnp.full(n, 1.0),
        d_x=jnp.full(n, .1),
        b_y=jnp.zeros(n),
        c_y=jnp.full(n, 1.0),
        k_y=jnp.full(n, 0.05),
    )

def deriv(state: State, params: Params, I_ext: jnp.ndarray) -> State:
    x, y = state.x, state.y
    x2 = x * x
    dx = params.a_x * (x2 * x) + params.b_x * x2 + params.c_x * x + params.d_x - y + I_ext
    dy = (params.b_y * x2 + params.c_y * x - y) * params.k_y
    return State(x=dx, y=dy)