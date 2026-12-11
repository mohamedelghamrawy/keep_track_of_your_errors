# Keep Track of Your Errors: Solving ILWE and Improving Attacks on ML-DSA

If you use this artifact in your work, please cite:
```
@misc{cryptoeprint:2026/2091,
      author = {Mohamed ElGhamrawy and Thomas Eisenbarth and Julius Hermelink and Anja Rabich and Florian Sieck and Silvan Streit and Jonas Thietke and Zhiyuan Zhang},
      title = {Keep Track of Your Errors: Solving {ILWE} and Improving Attacks on {ML}-{DSA}},
      howpublished = {Cryptology {ePrint} Archive, Paper 2026/2091},
      year = {2026},
      url = {https://eprint.iacr.org/2026/2091}
}
```

## Installation

**Requirements**:
1. python
2. rustc

**Steps**
```
git clone https://github.com/PQClean/PQClean.git samplers/attack/PQClean
git -C samplers/attack/PQClean checkout 202a8f96315f9ed219387a50f7e40d04af037ea8
./setup.sh
source .venv/bin/activate
./build.sh
```

**Test installation**:

```sh
python main.py run --repeat 1 --workers 10 config/test_*.json
```

## Regenerate evaluation results

Adjust the number of worker according to available RAM. 

### ILWE, CILWE and Timing Bit-Leakage Attack

```sh
python main.py run --repeat 10 --workers 1 config/paper_ilwe_*.json
OPENBLAS_NUM_THREADS=1 python main.py run --repeat 10 --workers 10 config/paper_cilwe_*.json
python main.py run --repeat 10 --workers 1 config/paper_attack_*.json
python reports/plot.py
```

### IG-based Filtering
```sh
python main.py run --repeat 10 --workers 1 config/paper_filter_attack_*.json
python reports/filter_summary.py
```

### Runtime and RAM profiling

Run each profile with seeds 0–9.

```sh
python reports/profile_solver.py config/paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_196.json --seed 0 --m-max 2000000
python reports/profile_solver.py config/paper_ilwe_tau_256_secret_bootle_table3_a_uniform_5_e_uniform_196.json --seed 0 --m-max 100000
python reports/profile_solver.py config/paper_cilwe_q_tau_39.json --seed 0 --q 0.90 --m-max 100000 --m-granularity 200
python reports/profile_solver.py config/paper_cilwe_q_tau_49.json --seed 0 --q 0.90 --m-max 100000 --m-granularity 1000
python reports/profile_solver.py config/paper_cilwe_q_tau_60.json --seed 0 --q 0.90 --m-max 100000 --m-granularity 200
python reports/profile_summary.py
```

## Directory structure

- `bp/`: Rust implementation of the belief-propagation backend.
- `config/`: JSON experiment configurations. See [`config/README.md`](config/README.md) for figure details.
- `evaluation/`: Orchestrates experiments: generates samples using `samplers/`, calls solvers from `solvers/`, and saves results to `results/` as described in JSON experiment configuration (under `config/`).
- `plots/data/`: PGFPlots `.dat` files.
- `preprocessors/`: Filtering, etc.
- `reports/`: Generates PGFPlots data and summaries for in-text results.
- `results/`: Raw JSON experiment results.
- `samplers/`: Generates samples for ILWE, CILWE, and attack.
- `sgx-attack/`: SGX-Step enclave/attacker experiment and analysis scripts. See [`sgx-attack/README.md`](sgx-attack/README.md) for more information.
- `solvers/`: Implements BP (ILWE/CILWE/Inequalities), OLS and Cauchy regression solvers.

## Remarks

- Usage of LLMs is disclosed through comments where it was used for writing code blocks.
- ML-DSA-65: Running `paper_cilwe_q_tau_49.json` and `paper_cilwe_q_high_q_tau_49.json` requires changing `SZ_MSG` from 5 to 9 in `bp/src/constants.rs` and running `./build.sh`
- `cilwe_q` averages: The CILWE-q experiment performs a binary search for the required number of relations, so different runs generally test different values of `m`. Consequently, each `correct` or `distance` point in `average` includes only the runs that happened to test that exact value of `m`, which does not necessarily include all runs. Use `average.required_relations` for cross-run comparisons. The search curves under `runs` were left for per-run diagnostics.
- Signature counting in `attack_m`: running with a small number m/threads ratio (or \delta m/threads ratio when using `reuse_samples`) leads to an overestimated number of signatures. Since each thread worker generates its own signatures to fill its asigned quota, this results in "wasted" signatures as each consumes generates signatures to complete its quota for $<k$ of the subkeys and discards the rest.
- The following configuration files require more than 10GB of RAM per worker:
    - `paper_cilwe_q_high_q_tau_{39,49,60}.json`
    - `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_{1000,2000,5000}.json`
    - `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_5_e_uniform_{1000,2000,5000}.json`
    - `paper_attack_q_0_{55,60,95}.json`
