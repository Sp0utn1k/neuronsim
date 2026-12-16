from .models import cubic_2d

# from . import hr4d  # add new models here

MODEL_REGISTRY = {
    "cubic-2d": cubic_2d,
}


def get_neuron_module(name: str):
    if name not in MODEL_REGISTRY:
        avail_models = list(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model '{name}'. Available: {avail_models}")
    return MODEL_REGISTRY[name]
