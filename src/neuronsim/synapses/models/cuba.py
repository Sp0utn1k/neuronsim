import jax.numpy as jnp

def compute_runtime_matrices(params):
    
    return {
        'wr': jnp.array(params['G'])
    }