from typing import NamedTuple, Callable

import jax

from ..utils import fast_sig

class Params(NamedTuple):
    input_var_id: int
    alpha: float
    beta: float
    k_sig: float
    x0_sig: float
    
def deriv(r: jax.Array, 
          x_pre: jax.Array, 
          params: Params):
    gamma = fast_sig(params.k_sig* (x_pre-params.x0_sig))
    return params.alpha * gamma * (1 - r) - params.beta * r

def init_params(**kwargs):
    
    return Params(**kwargs)
    