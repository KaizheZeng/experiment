# Reproducibility package — v10.31 (29 December 2026)

**Group Multi-Role Assignment for Budget-Constrained Advertising Delivery: Slot Commitments and Divided Planning**

Kaizhe Zeng, Haibin Zhu, Dongning Liu

This package rebuilds the instance family, the solvers and the numbers reported in
manuscript v10.31 (29 Dec 2026). It is self-contained: the derived Tenrec aggregates and
the canonical result CSVs are included, so no download is needed. The raw provider file
`cold_data_0.3.csv` (259 MB) is not redistributed here; `data/` holds the derived server,
category and indicator tables built from its Tenrec article subset (see `SUPPLEMENTARY.md`,
S7 item 7).

---

## 1. Environment

Python 3.10 with the packages in `requirements.txt`:

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip
```

Solver backends:

- **JOA, CG and LR implementations** use `pulp` with its bundled CBC binary.
- **JOA-flow** is a min-cost flow on the four-layer network of Fig. 3, solved by
  **OR-Tools 9.15 `SimpleMinCostFlow`** (`ortools.graph.python.min_cost_flow`), with the
  `networkx.network_simplex` fallback. Arc costs are `-round(Q * 1e9)`; every reported
  score is recomputed with the original `Q`, and agrees with the solver value to within
  `1e-8`.

---

## 2. Thirty-second check

```bash
cd src
python verify.py --m 100 --family gamma --it 0 --methods jom flow
```

Expected values (timings vary by machine):

```
m=100  family=gamma  iteration=0  all_num=800  CV=0.6986  |J|=182  |tensor|=(100, 182, 8)
method              sigma   alloc  elapsed_s
jom            700.137907     800         ...
flow           700.137907     800         ...
```

Terminal point of the ramp:

```bash
python verify.py --m 100 --family gamma --it 49 --methods jom flow
# jom 1179.863143  alloc 1603   (all_num = 1780)
```

**Iteration indexing.** `iteration` is 0-based in the code and 1-based in the manuscript:
`--it 0` is the first ramp point and `--it 49` is the fiftieth (`all_num = 800 + 20·it`).

---

## 3. Protocol of v10.31 (changes from v10.0)

- Every rule quota vector (SP rate-card, EP even, traffic-weighted EP) is **capped by the
  original slot quota**: `b[j,k] <- min(Lk[j,k], b[j,k])`. The cap binds on 15 (SP),
  26 (EP) and 24 (traffic-weighted EP) of 1,456 `(j,k)` entries, each by one unit, on the
  uniform `m = 100` instance.
- The rule's own fill uses the slot-averaged `Qbar[i,j]`; the rest of the day is completed
  by exact flow on the original limits (`Cells + flow` of Table III).
- Table VIII now averages ten seeds (2222–6666 and 7777–12121) over eight layouts. Its loss
  is the paired loss to JOA averaged over layouts and seed means; the 95% CI is the ten-seed
  mean ± `t * SD / sqrt(10)` (9 d.f.); per-seed losses are listed in S11. A budget-vector
  robustness check over five extra L draws (seeds 101–505) is reported in S11.
- Table VI loss column is the fourteen-point time-averaged gap to JOA (`985.44`). Its CG and
  LR timings are the three-repeat medians at t=25 from S8; the JOA/LP/flow rows come from
  the repeated benchmark.
- S12 holds out 30% of the Tenrec user-item rows in five stratified splits (seed 2026–2030),
  fits MinMax/entropy/TOPSIS on the training rows only, and scores plans on the held-out
  tensor: mean Q_train/Q_test Spearman 0.993; fixed-plan losses stay within 0.54 points of
  training losses and the architecture order holds 5/5.
- `SUPPLEMENTARY.md` is the v10.31 supplementary material (S1–S13) corresponding to the
  manuscript.

Config defaults applied by `verify.py` and all `*_mincap_*` scripts:

| Variable | Value | Meaning |
|---|---|---|
| `LA_EXACT_SUM` | 1 | per-slot capacities sum exactly to daily capacity |
| `LA_PEAK_MIX` | 0 | single demand profile |
| `AD_BUDGET_SCALE` | 1.25 | scales the daily budget vector; ΣL = 1611 (effective deliverable ceiling 1603) |
| `LJK_EXPAND` | 1.5 | per-slot quota multiplier (θ=1.5) |
| `BIG_START` / `BIG_STEP` | 800 / 20 | `all_num = 800 + 20·it` at m=100 |
| `RANDOM_SEED` | 2222 | default seed (ten-seed study: 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 11111, 12121) |

---

## 4. Layout

```
README.md
SUPPLEMENTARY.md                    v10.31 supplementary material (S1–S13)
requirements.txt
data/
  L_values.csv                      per-category volume L[j] (before AD_BUDGET_SCALE)
  servers_summary/global_summary.csv    play ratios of the ten base servers
  topsis_scores/scores_pivot_table_fed.csv   entropy-weight + TOPSIS scores
  processed/processed_data_{1..10}.csv      server-level six-indicator tables (for Fig. 7 variants)
data_heldout/                       Q_train/Q_test_s{2026..2030}.csv + q_correlation.csv (S12)
src/
  scale_common.py                   instance construction, capacity/volume law, Lk, La
  scale_solvers.py                  JOA, JOA-flow (OR-Tools), CG, LR and greedy fill
  sp_solver.py / ep_solver.py       pre-booked-spots and even-pacing baselines
  morph.py / morph_std.py           eight capacity families, CoV calibration
  run_commit_control.py             quota-rate helpers and fills used by SP/EP
  verify.py                         one-point check (section 2)
  run_tuned_full.py                 six sizes × eight families × fourteen ramp points
  run_cg_fix_full.py                CG closing rules
  run_cg_tableV.py                  CG side of the hand-off experiments
  run_lr_rounds.py                  LR rounds 10–3000, recovery rules
  run_ljk_expand.py                 pacing slack θ sweep
  run_rho_alpha.py                  budget ratio ρ × pacing slack θ grid
  run_pacing.py                     pacing deviation diagnostic
  run_scale.py                      generic runner (any family/method)
  run_multiseed.py                  forty instances at m=100
  _mincap_uniform_chain_20261227.py Table III/IV/V uniform m=100 min-cap chain + S1/S5 helpers
  _mincap_s1b_20261227.py           S1(b) cell-lock tier under min-cap
  _mincap_noise_20261227.py         S5 noise sensitivity under min-cap
  _exactflow_mincap_20261227.py     full min-cap exact-flow grid (Table VIII SP/EP, Fig. 4)
  _tab8_mincap_20261227.py          Table VIII five-seed statistics (first five seeds)
  _seeds10_mincap_20261227.py       Table VIII additional five seeds (7777–12121)
  _tab8_10seed_20261227.py          combine five + five seeds into the ten-seed table
  _ldraw_mincap_20261227.py         budget-vector L draws 101–505 (min-cap chain)
  _heldout_buildQ_20261228.py       five 70/30 interaction splits -> Q_train/Q_test (needs data/split_data)
  _heldout_mincap_20261228.py       held-out fixed-plan/oracle experiments (S12)
  _fig7_mincap_20261227.py          Fig. 7 score-construction SP/EP under min-cap
  exp_Q_sensitivity_20261207.py     score-construction variants (base/random/reversed/equal/click/read/like)
results/
  mincap_20261227/                  new CSVs: uniform_m100_chain.csv, summary.txt,
                                    table8_5seed.csv, table8_instances.csv, noise_mincap.csv,
                                    q_sensitivity_mincap.csv, s1b_cells.csv
  exactflow_mincap_20261227/all_configs.csv   full grid behind Fig. 4 and Table VIII
  seeds10_20261227/                  new_seeds.csv, table8_10seed.csv, table8_instances_10seed.csv
  ldraw_20261227/                    all_configs.csv, summary_ldraw.csv, summary.txt (2A)
  heldout_20261228/                  all_configs.csv, summary_heldout.csv (S12)
  multiseed/all_configs.csv         five seeds × eight layouts, JOA/CG (JOM, CG rows)
  multiseed_lr3k/all_configs.csv    LR 3000 with paired recovery
  exp_Q_sensitivity/                base sensitivity/cglr data for Fig. 7
  realL_20261228/                   half-real budget chain and CG/LR (S13)
  timing_20261228/                  same-batch single-thread timing, 3 repeats (S8)
  realL_20261228/                   half-real budget chain and CG/LR (S13)
  timing_20261228/                  same-batch single-thread timing, 3 repeats (S8)
  realL_20261228/                   half-real budget chain and CG/LR (S13)
  timing_20261228/                  same-batch single-thread timing, 3 repeats (S8)
  realL_20261228/                   half-real budget chain and CG/LR (S13)
  timing_20261228/                  same-batch single-thread timing, 3 repeats (S8)
```

---

## 5. Rebuilding the v10.31 numbers

All commands run from `src/`. The scripts set the paper environment variables above.

| Manuscript item | Command | Output |
|---|---|---|
| Table III, Table IV, Table V (uniform m=100) | `python _mincap_uniform_chain_20261227.py` | `results/mincap_20261227/uniform_m100_chain.csv`, `summary.txt` |
| S1(a)–(b) | `python _mincap_uniform_chain_20261227.py`; `python _mincap_s1b_20261227.py` | `uniform_m100_chain.csv`, `s1b_cells.csv` |
| Table VIII (10-seed means, CI, per-seed losses) | `python _seeds10_mincap_20261227.py` (5 new seeds; ~1 h, 8 workers) then `python _tab8_10seed_20261227.py` | `results/seeds10_20261227/table8_10seed.csv`, `table8_instances_10seed.csv` |
| L-draw robustness (S11) | `python _ldraw_mincap_20261227.py` | `results/ldraw_20261227/all_configs.csv`, `summary_ldraw.csv` |
| Fig. 4 SP/EP grey curves, Fig. 6 inputs | `python _exactflow_mincap_20261227.py --workers 8` | `results/exactflow_mincap_20261227/all_configs.csv` (1,120 tasks; ~3–4 min) |
| S5 noise | `python _mincap_noise_20261227.py` | `noise_mincap.csv` |
| Fig. 7 SP/EP | `python _fig7_mincap_20261227.py` | `q_sensitivity_mincap.csv` |
| Table VI timings (S8, same day, P-cores pinned, single thread) | `python run_timing_sameday.py`; `python run_timing_cglr_sameday.py` | `results/timing_20261228/` |
| S13 half-real budget vector | `python run_realL.py`; `python run_realL_cglr.py` (needs `RAW_TENREC_CSV` pointing to the raw Tenrec article sample) | `results/realL_20261228/` |
| Table VII / S9 | `run_cg_tableV.py`, `run_lr_rounds.py` | — |
| Fig. 5 grid | `run_rho_alpha.py`, `run_ljk_expand.py` | — |

`_tab8_mincap_20261227.py` and `_fig7_mincap_20261227.py` read the canonical CSVs included
under `results/`. Plotting scripts used a local figure-style module and are not included;
all plotted series are in the CSV files above and in `SUPPLEMENTARY.md`.

### Quick benchmark numbers in the manuscript

Uniform m=100, seed 2222, 14 ramp points, trapezoid mean (`985.5635` JOA):
- SP: bare 858.35 (12.91%), Quotas+flow 870.90 (11.63%), Cells+flow 919.12 (6.74%)
- EP: bare 835.43 (15.23%), Quotas+flow 848.15 (13.94%), Cells+flow 920.17 (6.64%)
- Table VIII ten-seed means: JOA 985.96, CG 962.49 (loss 2.38%), LR 978.52 (0.76%),
  SP 914.51 (7.25%), EP 914.69 (7.23%); further details in `results/seeds10_20261227/table8_10seed.csv`.
- Budget-vector draws (S11): across five new L draws the order is unchanged; losses range
  CG 2.08–2.17%, LR 0.65–0.74%, SP 6.20–6.75%, EP 6.05–6.61%.
- Held-out interaction splits (S12): mean Spearman 0.993; fixed-plan losses 2.21–2.65% (CG),
  0.69–0.74% (LR), 6.92–8.11% (SP), 6.87–8.08% (EP); order holds 5/5.
- Fig. 7 SP/EP min-cap range: 6.7–9.1% (SP 6.73–9.11, EP 6.26–8.87).

---

## 6. Notes and limitations

- Every rule is capped by the original slot quota; this is the v10.2 interpretation of
  `AD_Editorial_Assessment_v10.0`, item 3.
- No field delivery trace is included. S5 uses synthetic cell-wise multiplicative noise. S12 is a cross-sectional held-out score split, not a temporal trace, and S13 only re-assigns the same 182 Beta budget values by real category frequency rather than observing real budgets.
- The raw Tenrec sample `cold_data_0.3.csv` is not bundled; the derived aggregates in
  `data/` reproduce every scripted quantity here. The dataset is the article-domain subset
  (20 fields, including `comment_count`, `read_percentage`, `read_time`, `category_second`);
  see `SUPPLEMENTARY.md` S7 item 7.
- Cite the manuscript v10.31 and this repository: https://github.com/KaizheZeng/experiment.

---

## 7. Additions in v10.3–v10.31

- **Proposition 2 (exact slot-decomposition criterion).** Independent locally feasible slot
  plans respect every daily cap if and only if, for every category `j`, the sum over the eight
  slots of the smaller of its slot quota `Lk[j,k]` and the number of servers with
  `Lak[i,k] > 0` does not exceed its daily budget `L[j]`. On the uniform instance, 176 of 182
  categories fail this test at theta = 1.5 (largest excess 7) and all 182 pass at theta = 1
  under exact integer apportionment. Statistics are in `SUPPLEMENTARY.md` S2.
- **Table III commitment scopes.** The two single-commitment policies are named `quota-only`
  (rule category-slot counts, capped by original slot quotas) and `cell-only` (fixed cells).
  They are not nested. At t = 50, unplaced volume is 168 (SP) and 274 (EP) under combined and
  quota-only, and 11 and 14 under cell-only.
- **Table VI same-batch timing (S8).** Three repeats, single thread, pinned to P-cores on an
  i5-13490F at t = 25: MILP-CBC 6.42 s, MILP-HiGHS 5.61 s, LP-CBC 4.81 s, LP-HiGHS 1.59 s,
  flow 0.33 s; CG R = 1/5/10 10.45/15.40/31.11 s, LR 300/3000 4.09/10.53 s; CP-SAT 31.7 s
  (one run, 1 worker). Raw rows are in `results/timing_20261228/`.
- **S13 half-real budget vector.** The same 182 budget values (sum 1611) are re-assigned by
  real Tenrec article category frequency (2,702,460 records, frequencies 1020–125559), largest
  budget to the most frequent category. The order JOA > LR > CG > max(SP, EP) is preserved:
  cell-only losses both 6.82%, CG 2.16%, LR 0.78%. Raw series are in `results/realL_20261228/`.
  Set `RAW_TENREC_CSV` to the local raw file when rerunning `run_realL*.py`, since the 259 MB
  provider file is not redistributed here.
- **Fang et al. [26] (ICDM 2019).** Cited in Section II to contrast user-level contracts and real-time pacing in live delivery with the offline service allocation studied here.

- **v10.15–v10.31 text revisions.** These versions change the manuscript text only (table-reading paragraphs, service-procedure/positioning/scope paragraphs, logic and wording fixes, Section III trimming, page-layout balancing). They do not change any number, table, figure, script or result file in this package.
