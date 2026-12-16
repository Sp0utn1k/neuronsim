import jax.numpy as jnp


def fast_sig(z):
    """Smooth bounded sigmoid approximation: 0.5 * (z / (1 + |z|) + 1)."""
    return 0.5 * (z / (1.0 + jnp.abs(z)) + 1.0)
