import click
import numpy as np
from evaluation import get_help, run_json
from evaluation.run import run_jsons
from noise_type import NoiseType
from samplers import cilwe_sample, ilwe_sample
from samplers.attack.interface import attack_sample
from samplers.attack.param import params_for_tau
from solvers import (
    BPILWESolver,
    BPCILWESolver,
    CauchyRegSolver,
    LinRegSolver,
    ScaleMode,
    BPIneqSolver,
)
from util import EnumChoice
from dist_types import DistType
from hint_solver import get_sz_msg


@click.group()
def cli():
    """Main entry point."""
    pass


@cli.command()
@click.argument("files", type=str, nargs=-1, required=True)
@click.option("--repeat", type=int, default=1)
@click.option("--workers", type=int, default=None)
def run(files, repeat, workers):
    single = workers == 1 or (len(files) == 1 and repeat == 1)
    if single:
        for f in files:
            run_json(f, repeat)
    else:
        run_jsons(list(files), repeat, workers=workers)


@cli.command()
def json_help():
    print(get_help())


@cli.command()
@click.argument("m", type=int)
@click.option("--eta", type=int, default=None)
@click.option("--n", type=int, default=None, help="Secret size")
@click.option("--dist_a", type=EnumChoice(DistType), default=DistType.UNIFORM)
@click.option("--dist_e", type=EnumChoice(DistType), default=DistType.BINOMIAL)
@click.option("--dist_param_a", type=int, default=10)
@click.option("--dist_param_e", type=int, default=10)
@click.option("--tau", type=int, default=256)
@click.option("--seed", type=int, default=None)
@click.option("--filter", type=int, default=None)
@click.option("--max_iter", type=int, default=50)
@click.option("--enable_bp/--disable_bp", default=True)
@click.option("--enable_linreg/--disable_linreg", default=True)
@click.option("--max_samples", type=int, default=None)
def ilwe(
    m,
    eta,
    n,
    dist_a,
    dist_e,
    dist_param_a,
    dist_param_e,
    tau,
    seed,
    filter,
    max_iter,
    enable_bp,
    enable_linreg,
    max_samples,
):
    params = params_for_tau(tau)
    if eta is None:
        eta = params.ETA
    if n is None:
        n = params.N

    eta_expected = get_sz_msg()
    assert 2 * eta + 1 == eta_expected, f"Please recompile bp with SZ_MSG set to {2*eta+1=} (currently {eta_expected})"
    dist_a = (dist_a, dist_param_a)
    dist_e = (dist_e, dist_param_e)
    dist_s = (DistType.UNIFORM, eta)
    rng = np.random.default_rng(seed)
    key_prior = {v: 1 / (2 * eta + 1) for v in range(-eta, eta + 1)}
    a, z, s, _ = ilwe_sample(
        n=n,
        m=m,
        dist_a=dist_a,
        dist_e=dist_e,
        dist_s=dist_s,
        tau=tau,
        s=None,
        rng=rng
    )
    solvers = []
    if enable_bp:
        solver = BPILWESolver(s, filter, max_iter, key_prior, dist_a, dist_e, tau, n)
        solvers.append(solver)
    if enable_linreg:
        solver = LinRegSolver(s, ScaleMode.DISABLED, noise_dist=None)
        solvers.append(solver)
    total_samples = m
    while True:
        if max_samples is not None:
            print("")
            print("=" * 10 + f" {total_samples} samples " + "=" * 20)
        total_samples += m
        for solver in solvers:
            if solver.is_fully_recovered():
                continue
            print("")
            print("-" * 10 + f" {solver.get_name()} " + "-" * 10)
            solver.add_relations(a, z)
            solver.construct()
            solver.solve()

        if (
            max_samples is None
            or total_samples > max_samples
            or all(s.is_fully_recovered() for s in solvers)
        ):
            break
        a, z, _, _ = ilwe_sample(
            n=n,
            m=m,
            dist_a=dist_a,
            dist_e=dist_e,
            dist_s=dist_s,
            tau=tau,
            s=s,
            rng=rng,
            quiet=False,
        )


@cli.command()
@click.argument("m", type=int)
@click.argument("q", type=float)
@click.option("--eta", type=int, default=None)
@click.option("--seed", type=int, default=None)
@click.option("--tau", type=int, default=39)
@click.option("--filter", type=int, default=None)
@click.option("--max_iter", type=int, default=50)
@click.option("--enable_bp/--disable_bp", default=True)
@click.option("--enable_cauchy/--disable_cauchy", default=True)
@click.option("--max_samples", type=int, default=None)
@click.option("--error_abs", type=int, default=None)
def cilwe(
    m,
    q,
    eta,
    seed,
    tau,
    filter,
    max_iter,
    enable_bp,
    enable_cauchy,
    max_samples,
    error_abs,
):
    params = params_for_tau(tau)
    dim = params.N
    if eta is None:
        eta = params.ETA
    if error_abs is None:
        error_abs = 2 * eta * tau

    eta_expected = get_sz_msg()
    assert 2 * eta + 1 == eta_expected, f"Please recompile bp with SZ_MSG set to {2*eta+1=} (currently {eta_expected})"
    assert q <= 1 and q >= 0
    rng = np.random.default_rng(seed)
    a, b, s = cilwe_sample(
        n=m,
        q=q,
        tau=tau,
        beta=None,
        dim=dim,
        eta=eta,
        rng=rng,
    )
    key_prior = {v: 1 / (2 * eta + 1) for v in range(-eta, eta + 1)}
    solvers = []
    if enable_bp:
        solver = BPCILWESolver(filter, max_iter, s, key_prior, error_abs, tau, eta)
        solvers.append(solver)
    if enable_cauchy:
        solver = CauchyRegSolver(s, tau, eta)
        solvers.append(solver)
    total_samples = m
    while True:
        if max_samples is not None:
            print("")
            print("=" * 10 + f" {total_samples} samples " + "=" * 20)
        total_samples += m
        for solver in solvers:
            if solver.is_fully_recovered():
                continue
            print("")
            print("-" * 10 + f" {solver.get_name()} " + "-" * 10)
            solver.add_relations(a, b, [q for _ in range(len(a))])
            solver.construct()
            solver.solve()
        if (
            max_samples is None
            or total_samples > max_samples
            or all(s.is_fully_recovered() for s in solvers)
        ):
            break
        a, b, _ = cilwe_sample(
            n=m,
            q=q,
            tau=tau,
            beta=s,
            dim=dim,
            eta=eta,
            rng=rng,
        )


# TODO: Implement different variants
@cli.command()
@click.argument("m", type=int)
@click.option("--q", type=float, default=1)
@click.option("--tau", type=int, default=39)
@click.option("--max_iter", type=int, default=50)
@click.option("--filter", type=int, default=None)
@click.option("--seed", type=int, default=None)
@click.option("--all_sign_bits/--only_leak_bits", default=False)
@click.option("--enable_bp/--disable_bp", default=True)
@click.option("--enable_linreg/--disable_linreg", default=True)
@click.option("--enable_cauchy/--disable_cauchy", default=False)
@click.option("--print_steps", default=5000)
def attack(
    m,
    q,
    tau,
    max_iter,
    filter,
    seed,
    all_sign_bits,
    enable_bp,
    enable_linreg,
    enable_cauchy,
    print_steps,
):
    assert q <= 1 and q >= 0
    assert tau == 39, "attack() is only compatible with ML-DSA44."

    params = params_for_tau(tau)
    rng = np.random.default_rng(seed)
    print(f"Sampling {m} relations..")
    ilwe, ineq, _, s2, p, signature_count = attack_sample(
        m, q, all_sign_bits, rng=rng, print_steps=print_steps
    )
    print(f"Signatures needed: {signature_count}")
    print("Done sampling.")
    key_prior = {v: 1 / (2 * params.ETA + 1) for v in range(-params.ETA, params.ETA + 1)}
    for k in range(params.K):
        print("=" * 10 + f" Subkey {k} " + "=" * 10)
        solvers = []
        if enable_bp:
            solver = BPIneqSolver(
                filter=filter,
                max_iter=max_iter,
                key_prior=key_prior,
                key=s2[k],
                tau=params.TAU,
            )
            a, b = ineq[0][k], ineq[1][k]
            solver.add_relations(a, b, p)
            solvers.append(solver)
        if enable_linreg:
            solver = LinRegSolver(
                key=s2[k],
                scale_mode=ScaleMode.UNKNOWN if p < 1 else ScaleMode.DISABLED,
                noise_dist=(NoiseType.PROB, p),
            )
            solver.add_relations(ilwe[0][k], ilwe[1][k])
            solvers.append(solver)
        if enable_cauchy:
            solver = CauchyRegSolver(key=s2[k], tau=params.TAU,eta = params.ETA)
            solver.add_relations(ilwe[0][k], ilwe[1][k], None)
            solvers.append(solver)
        for solver in solvers:
            if solver.is_fully_recovered():
                continue
            name = solver.get_name()
            print("")
            print("-" * 10 + f" {name} " + "-" * 10)
            solver.construct()
            solver.solve()
            print()


if __name__ == "__main__":
    cli()
