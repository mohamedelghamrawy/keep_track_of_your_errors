from .params import *


def get_help():
    general = (
        "The 'run' function runs JSON files containing parameters for experiments.\n\n"
    )
    type_options = "In the JSON, set name to 'ilwe', 'cilwe_m' (run over different numbers of samples), or 'cilwe_q' (run over different qs).\n"
    remaining_params = "The remaining params are as follows.\n\n"
    ilwe = f"For ILWE:\n\tRequired:\n\t\t{
        json.dumps(list(required_ilwe))
    }\n\tOptional:\n\t\t{json.dumps(list(optional_ilwe))}\n\n"
    cilwe_m = f"For CILWE (over m):\n\tRequired:\n\t\t{
        json.dumps(list(required_cilwe_m))
    }\n\tOptional:\n\t\t{json.dumps(list(optional_cilwe_m))}\n\n"
    cilwe_q = f"For CILWE (over q):\n\tRequired:\n\t\t{
        json.dumps(list(required_cilwe_q))
    }\n\tOptional:\n\t\t{json.dumps(list(optional_cilwe_q))}\n\n"
    attack_q = f"For ATTACK (over q):\n\tRequired:\n\t\t{
        json.dumps(list(required_attack_q))
    }\n\tOptional:\n\t\t{json.dumps(list(optional_attack_q))}\n\n"
    attack_m = f"For ATTACK (over m):\n\tRequired:\n\t\t{
        json.dumps(list(required_attack_m))
    }\n\tOptional:\n\t\t{json.dumps(list(optional_attack_m))}\n\n"
    filter = f"For filter:\n\tRequired:\n\t\t{
        json.dumps(list(required_filter))
    }\n\tOptional:\n\t\t{json.dumps(list(optional_filter))}\n\n"
    filter_attack = f"For filter_attack:\n\tRequired:\n\t\t{
        json.dumps(list(required_filter_attack))
    }\n\tOptional:\n\t\t{json.dumps(list(optional_filter_attack))}\n\n"
    parallel = (
        "Run experiments in parallel with the command-line --workers option. "
        "Use multiple files or --repeat greater than 1 to create parallel tasks."
    )
    return (
        general
        + type_options
        + remaining_params
        + ilwe
        + cilwe_m
        + cilwe_q
        + attack_m
        + attack_q
        + filter
        + filter_attack
        + parallel
    )
