from .models import coba, cuba

REQUIRED_PARAMS = ["wr", "wxr"]

EMPTY_PARAMS_DICT = {k: None for k in REQUIRED_PARAMS}


def init_synapse(in_params):
    out_params = {
        "in_id": in_params["trace_var_id"],
        "out_id": in_params["output_var_id"],
    }

    synapse_module = None
    match in_params["model"].lower():
        case "cuba":
            synapse_module = cuba
        case "coba":
            synapse_module = coba
        case _:
            raise ValueError(f"Synapse model {in_params['model']} not recognised.")

    out_params = out_params | synapse_module.compute_runtime_matrices(in_params)
    out_params = EMPTY_PARAMS_DICT | out_params

    return out_params


def init_all_synapses(params_list, merge=True):
    params_list = [init_synapse(p) for p in params_list]
    if merge:
        return merge_same_in_out(params_list)
    return params_list


def merge_same_in_out(params_list):
    n = len(params_list)
    for i in range(n):
        for j in range(i + 1, n):
            pi = params_list[i]
            pj = params_list[j]
            if pi["in_id"] == pj["in_id"] and pi["out_id"] == pj["out_id"]:
                params_list[i] = add_params_dicts(pi, pj)
                params_list.pop(j)
                return merge_same_in_out(params_list)
    return params_list


def add_params_dicts(p1, p2):
    p_out = p1.copy()
    for key in REQUIRED_PARAMS:
        if p1[key] is None:
            p_out[key] = p2[key]
        elif p2[key] is None:
            p_out[key] = p1[key]
        else:
            p_out[key] = p1[key] + p2[key]

    return p_out


def compute_synapse_current(traces, neurons, synapse_params, i):
    for synapse in synapse_params:
        out_id = synapse["out_id"]
        r = traces[synapse["in_id"]]
        x = neurons[out_id]
        wr = synapse["wr"]
        wxr = synapse["wxr"]

        if wr is not None:
            i = i.at[out_id].add(wr @ r)
        if wxr is not None:
            i = i.at[out_id].add(x * (wxr @ r))

    return i
