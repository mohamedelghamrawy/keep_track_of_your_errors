import json
from util import vprint
from samplers.attack.param import params_for_tau


required_ilwe = {
    "name",
    "ms",
    "tau",
    "dist_a",
    "dist_e",
    "dist_param_e",
    "dist_param_a",
}
optional_ilwe = {"seed", "enable_bp", "enable_linreg", "filter", "max_iter", "ofile", "secret"}

required_cilwe_m = {"name", "ms", "q"}
optional_cilwe_m = {
    "seed",
    "enable_bp",
    "enable_cauchy",
    "filter",
    "max_iter",
    "ofile",
    "tau",
    "error_abs",
}


required_cilwe_q = {"name", "qs", "m_max", "m_granularity", "m_tolerance"}
optional_cilwe_q = {
    "seed",
    "m_min",
    "m_expansion_factor",
    "enable_bp",
    "enable_cauchy",
    "filter",
    "max_iter",
    "ofile",
    "tau",
    "error_abs",
}

required_attack_q = {"name", "m", "qs"}
optional_attack_q = {
    "seed",
    "enable_bp",
    "enable_linreg",
    "enable_cauchy",
    "filter",
    "filter_types",
    "max_iter",
    "ofile",
    "all_bits",
    "attack_threads",
    "print_steps",
}


required_attack_m = {"name", "ms", "q"}
optional_attack_m = {
    "seed",
    "enable_bp",
    "enable_linreg",
    "enable_cauchy",
    "filter",
    "filter_types",
    "max_iter",
    "ofile",
    "all_bits",
    "reuse_samples",
    "attack_threads",
    "print_steps",
}

required_filter = {
    "name",
    "m_cilwe",
    "m_ilwe",
    "filters_ilwe",
    "filters_cilwe",
    "q",
    "dist_a",
    "dist_param_a",
    "dist_e",
    "dist_param_e",
}
optional_filter = {"seed", "max_iter", "ofile", "tau", "error_abs"}

required_filter_attack = {"name", "ms", "filters", "q"}
optional_filter_attack = {
    "seed",
    "max_iter",
    "ofile",
    "all_bits",
    "attack_threads",
    "print_steps",
    "filter_types",
}


def get_opt_param_cilwe(params, quiet=False):
    enable_bp = params.get("enable_bp", True)
    params["enable_bp"] = enable_bp
    enable_cauchy = params.get("enable_cauchy", True)
    params["enable_cauchy"] = enable_cauchy
    max_iter = params.get("max_iter", 50)
    params["max_iter"] = max_iter
    filter = params.get("filter", None)
    params["filter"] = filter
    seed = params.get("seed", None)
    params["seed"] = seed
    tau = params.get("tau", 39)
    params["tau"] = tau
    error_abs = params.get("error_abs", 2 * tau * params_for_tau(tau).ETA)
    params["error_abs"] = error_abs
    vprint(quiet, f"Parameters:\n{json.dumps(params, indent=2)}")
    return enable_bp, enable_cauchy, max_iter, filter, seed, tau, error_abs


def get_opt_param_attack(params, quiet=True):
    enable_bp = params.get("enable_bp", True)
    params["enable_bp"] = enable_bp
    enable_linreg = params.get("enable_linreg", True)
    params["enable_linreg"] = enable_linreg
    enable_cauchy = params.get("enable_cauchy", True)
    params["enable_cauchy"] = enable_cauchy
    max_iter = params.get("max_iter", 50)
    params["max_iter"] = max_iter
    filter = params.get("filter", None)
    params["filter"] = filter
    seed = params.get("seed", None)
    params["seed"] = seed
    all_bits = params.get("all_bits", False)
    params["all_bits"] = all_bits
    params["attack_threads"] = params.get("attack_threads", 1)
    params["print_steps"] = params.get("print_steps", 5000)
    vprint(quiet, f"Parameters:\n{json.dumps(params, indent=2)}")
    return enable_bp, enable_linreg, enable_cauchy, max_iter, filter, seed, all_bits


def check_params(params, required, others):
    assert (
        required <= params.keys()
    ), f"Not all required parameters were passed. Please ensure to set all of these parameters: {required}"
    assert (
        params.keys() <= required | others
    ), f"Unknown parameters. Required parameters are {required} and optional parameters are {others}"
