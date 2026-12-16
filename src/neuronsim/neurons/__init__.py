from .models import cubic_2d

# from . import hr4d  # add new models here

MODEL_REGISTRY = {
    "cubic-2d": cubic_2d,
}

def get_neuron_module(name: str):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name]
