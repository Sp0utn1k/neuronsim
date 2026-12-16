import jax.numpy as jnp

from ..solvers import get_solver
from . import bilinear_kinetic, linear_activity

TRACES_DERIV_REGISTREY = {
    "linear": linear_activity,
    "1st-order": linear_activity,
    "bilinear": bilinear_kinetic,
    "kinetic": bilinear_kinetic,
}


def get_trace_module(trace):
    if callable(trace):
        return trace
    if trace not in TRACES_DERIV_REGISTREY:
        avail_traces = list(TRACES_DERIV_REGISTREY.keys())
        raise ValueError(f"Unknown trace model {trace}. Available: {avail_traces}")
    return TRACES_DERIV_REGISTREY[trace]


def init_trace(
    trace_name, neuron_state, params_dict=None, solver="euler", input_var_id=0, **kwargs
):

    params_dict = {} if params_dict is None else params_dict
    trace_state = neuron_state[input_var_id].copy().at[:].set(0)
    trace_module = get_trace_module(trace_name)
    trace_params = trace_module.init_params(
        input_var_id=input_var_id, **params_dict, **kwargs
    )

    step_fn = get_solver(solver)
    deriv_fn = trace_module.deriv
    next_trace_fn = get_next_trace_fn(step_fn, deriv_fn)
    return trace_state, trace_params, next_trace_fn


def init_traces_batch(traces_setup, neuron_state):
    if len(traces_setup) == 0:
        return None, None
    traces_states = []
    traces_params = []
    traces_update_functions = []
    for setup in traces_setup:
        state, params, update_fn = init_trace(
            setup["model"],
            neuron_state,
            **{k: v for k, v in setup.items() if k != "model"},
        )
        traces_states.append(state)
        traces_params.append(params)
        traces_update_functions.append(update_fn)

    update_all_traces_fn = get_update_all_fn(traces_update_functions)
    return jnp.array(traces_states), traces_params, update_all_traces_fn


def get_update_all_fn(traces_update_fns):
    def _update_all_traces(states, all_params, neuron_state, dt):
        for i, (r, params, update_fn) in enumerate(
            zip(states, all_params, traces_update_fns, strict=True)
        ):
            states = states.at[i].set(update_fn(r, params, neuron_state, dt))
        return states

    return _update_all_traces


def get_next_trace_fn(step_fn, deriv_fn):

    def _next_trace_fn(trace_state, trace_params, neuron_state, dt):
        input_var_id = trace_params.input_var_id
        x_pre = neuron_state[input_var_id]
        return step_fn(deriv_fn, trace_state, dt, x_pre, trace_params)

    return _next_trace_fn
