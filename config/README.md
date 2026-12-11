# Experimental Configuration(s)

Configurations are under `config/` while results are under `results/`.

## Figure 2 — ILWE sample complexity ($B_a = 1$)

Experiment(s): `evaluation.experiments.run_experiment_ilwe`

Configuration(s)/Result(s):

- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_78.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_120.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_196.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_1000.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_2000.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_5000.json`

PGFPlots `.dat` generation: `reports.plot.plot_ilwe_uniform_e`

PGFPlots `.dat` file(s):

- `plots/data/ilwe_uniform_e_secret_sparse_a_uniform_1_BP-ILWE.dat`
- `plots/data/ilwe_uniform_e_secret_sparse_a_uniform_1_LinReg.dat`

## Figure 3 — CILWE sample complexity for ML-DSA-44

Experiment(s): `evaluation.experiments.run_experiment_cilwe_q`

Configuration(s)/Result(s):

- `paper_cilwe_q_tau_39.json`

PGFPlots `.dat` generation: `reports.plot.plot_cilwe_q`

PGFPlots `.dat` file(s):

- `plots/data/cilwe_q_tau_39_BP-CILWE.dat`
- `plots/data/cilwe_q_tau_39_CauchyReg.dat`

## Figure 5 — ML-DSA-44 timing-attack complexity

Plotted error rates $p_{err} = 1 - q$.

Experiment(s): `evaluation.experiments.run_experiment_attack_m`

Configuration(s)/Result(s):

- `paper_attack_q_1_00.json`
- `paper_attack_q_0_95.json`
- `paper_attack_q_0_90.json`
- `paper_attack_q_0_85.json`
- `paper_attack_q_0_80.json`
- `paper_attack_q_0_75.json`
- `paper_attack_q_0_70.json`
- `paper_attack_q_0_65.json`
- `paper_attack_q_0_60.json`
- `paper_attack_q_0_55.json`

PGFPlots `.dat` generation: `reports.plot.plot_attack_m_with_noise`

PGFPlots `.dat` file(s):

- `plots/data/attack_m_with_noise_BP-Ineq.dat`
- `plots/data/attack_m_with_noise_LinReg.dat`

## Figure 6 — ILWE sample complexity ($B_a = 5$)

Experiment(s): `evaluation.experiments.run_experiment_ilwe`

Configuration(s)/Result(s):

- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_5_e_uniform_78.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_5_e_uniform_120.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_5_e_uniform_196.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_5_e_uniform_1000.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_5_e_uniform_2000.json`
- `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_5_e_uniform_5000.json`

PGFPlots `.dat` generation: `reports.plot.plot_ilwe_uniform_e`

PGFPlots `.dat` file(s):

- `plots/data/ilwe_uniform_e_secret_sparse_a_uniform_5_BP-ILWE.dat`
- `plots/data/ilwe_uniform_e_secret_sparse_a_uniform_5_LinReg.dat`

## Figure 7 — Effect of ILWE error distribution

Experiment(s): `evaluation.experiments.run_experiment_ilwe`

Configuration(s)/Result(s):

- Uniform errors, $U(17)$: `paper_ilwe_tau_256_a_uniform_1_e_uniform_17.json`
- Discrete Gaussian errors, $D_{Z,10}$: `paper_ilwe_tau_256_a_1_e_10.json`

PGFPlots `.dat` generation: `reports.plot.plot_e_dist`

PGFPlots `.dat` file(s):

- `plots/data/ilwe_e_dist_uniform.dat`
- `plots/data/ilwe_e_dist_dgaussian.dat`

## Figure 8 — Effect of ILWE secret distribution

Experiment(s): `evaluation.experiments.run_experiment_ilwe`

Configuration(s)/Result(s):

- Uniform secret: `paper_ilwe_tau_256_a_uniform_1_e_uniform_120.json`
- Sparse secret: `paper_ilwe_tau_256_secret_bootle_table3_a_uniform_1_e_uniform_120.json`

PGFPlots `.dat` generation: `reports.plot.plot_ilwe_secret_sparsity`

PGFPlots `.dat` file(s):

- `plots/data/ilwe_secret_sparsity_BP-ILWE.dat`
- `plots/data/ilwe_secret_sparsity_LinReg.dat`

## Figure 9 — Effect of sampling vector sparsity

Experiment(s): `evaluation.experiments.run_experiment_ilwe`

Configuration(s)/Result(s):

- `tau = 39`: `paper_ilwe_tau_39_a_20_e_10.json`
- `tau = 60`: `paper_ilwe_tau_60_a_20_e_10.json`
- `tau = 256`: `paper_ilwe_tau_256_a_20_e_10.json`

PGFPlots `.dat` generation: `reports.plot.plot_a_sparsity`

PGFPlots `.dat` file(s):

- `plots/data/ilwe_a_sparsity_BP-ILWE.dat`
- `plots/data/ilwe_a_sparsity_LinReg.dat`

## Figure 10 — CILWE sample complexity for ML-DSA-65 and ML-DSA-87

Experiment(s): `evaluation.experiments.run_experiment_cilwe_q`

Configuration(s)/Result(s):

- ML-DSA-65 (`tau = 49`): `paper_cilwe_q_tau_49.json`
- ML-DSA-87 (`tau = 60`): `paper_cilwe_q_tau_60.json`

PGFPlots `.dat` generation: `reports.plot.plot_cilwe_q`

PGFPlots `.dat` file(s):

- `plots/data/cilwe_q_tau_49_BP-CILWE.dat`
- `plots/data/cilwe_q_tau_49_CauchyReg.dat`
- `plots/data/cilwe_q_tau_60_BP-CILWE.dat`
- `plots/data/cilwe_q_tau_60_CauchyReg.dat`

## Figure 11 — CILWE sample complexity for high concealment rates

Experiment(s): `evaluation.experiments.run_experiment_cilwe_q`

Configuration(s)/Result(s):

- ML-DSA-44 (`tau = 39`): `paper_cilwe_q_high_q_tau_39.json`
- ML-DSA-65 (`tau = 49`): `paper_cilwe_q_high_q_tau_49.json`
- ML-DSA-87 (`tau = 60`): `paper_cilwe_q_high_q_tau_60.json`

PGFPlots `.dat` generation: `reports.plot.plot_cilwe_q_high_q`

PGFPlots `.dat` file(s):

- `plots/data/cilwe_q_high_q.dat`
