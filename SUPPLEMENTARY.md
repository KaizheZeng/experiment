# Supplementary Material (v10.13, 29 Dec 2026)

*Group Multi-Role Assignment for Budget Constrained Advertising Delivery* — supplementary audits for the editorial assessment (AD_Editorial_Assessment_v10.0, 26 Dec 2026) and the 10.2 revision. All commitment and execution figures follow the main manuscript's unified exact-flow protocol with every rule quota capped by the original slot quota (effective cap min{Lk[j,k], rule quota}).

**Data note.** S1–S3, S5 use the current local pipeline. ΣL[j] = 1611, but the *effective* deliverable ceiling is 1603: five categories have all per-slot quotas zero (total budget 7) and one further category can place only one of its two units (short 1), so 8 units are structurally unplaceable. Thus no-bypass max-flow = 1603 and Table III's 100% fulfilment is 1603/1603 of the feasible ceiling (99.5% of absolute 1611). S3 exhibits exactly these 8 short units at t≥45. JOA 985.5635 (current run) vs 985.444 (pre-unification archived Table III) differ by 0.012% from minor code-version drift, not from a different L vector; the main manuscript reports the unified value 985.56 throughout. In 10.2 every rule quota vector (SP rate-card, EP even, traffic-weighted EP) is capped by Lk[j,k] before the fill: 15 (SP), 26 (EP) and 24 (traffic-weighted EP) of 1456 (j,k) entries would otherwise exceed the original slot quota by 1. All numbers below are after this cap.

## S1. Commitment cost under two commitment definitions (uniform, m = 100, seed 2222, 14 ramp points, trapezoid mean)

Definition: V* = JOA; V_fixed = exact flow keeping only the named commitments fixed; V_rule = rule's own fill evaluated on Q[i,j,k]. Commitment cost = V* − V_fixed; execution cost = V_fixed − V_rule. Every rule quota is capped by the original Lk[j,k], so the baseline constraints stay in force.

### (a) Category–slot quota counts fixed (server choice open) — main Table IV

| Rule / initial fill score | V_fixed | V_rule | Commitment (pt / %) | Execution (pt / %) |
|---|---:|---:|---:|---:|
| SP, slot-averaged Qbar fill | 870.90 | 858.35 | 114.66 / 11.63% | 12.55 / 1.27% |
| SP, slot-resolved Q fill | 870.90 | 861.02 | 114.66 / 11.63% | 9.88 / 1.00% |
| EP, slot-averaged Qbar fill | 848.15 | 835.43 | 137.41 / 13.94% | 12.72 / 1.29% |
| EP, slot-resolved Q fill | 848.15 | 838.88 | 137.41 / 13.94% | 9.27 / 0.94% |
| JOA (V*) | 985.56 | — | — | — |

### (b) Actual placement cells (i,j,k) locked (server also fixed) — main Table III

| Rule | V_fixed(cells) | V_rule (same exact-flow protocol) | Commitment (pt / %) | Execution (pt / %) |
|---|---:|---:|---:|---:|
| SP, cells from Qbar fill | 919.12 | 919.12 | 66.44 / 6.74% | 0.00 / 0.00% |
| SP, cells from slot-resolved fill | 924.22 | 924.22 | 61.35 / 6.22% | 0.00 / 0.00% |
| EP, cells from Qbar fill | 920.17 | 920.17 | 65.39 / 6.64% | 0.00 / 0.00% |
| EP, cells from slot-resolved fill | 925.66 | 925.66 | 59.91 / 6.08% | 0.00 / 0.00% |

Under the cell-lock exact-flow protocol used throughout the main manuscript (Table III, Cells + flow), the rule commits placement cells and exact flow completes the remaining day. This is exactly the V_fixed(cells) counterfactual, so V_rule equals V_fixed(cells) and the execution term is zero by construction. The entire cell-lock gap is therefore advance commitment. Under the symmetric volume-quality decomposition of the commitment term, 75.1% (SP) and 77.3% (EP) is unplaced volume, the rest placement quality. The earlier greedy top-up deployment path (918.24 for SP, 917.98 for EP) and the uncapped-quota values of 10.0 (871.83 / 848.79 and 919.55 / 920.01) are superseded so that the main text and this supplement share one exact-flow caliber.

Interpretation: fixing counts only (leaving server choice and cells to exact flow) costs 11.6–13.9% of V*; fixing actual placements costs only 6.1–6.7% of V*, with no execution loss under the unified protocol. The large count-level cost is the price of committing quota distribution, not of server choice.

## S2. Corollary 1(b) controls (uniform, m = 100, seed 2222, t = 25; 14-point instance family)

| Control | Joint value | Independent per-slot sum | Difference |
|---|---:|---:|---:|
| B: Oracle control at θ = 1.5, pass JOA optimal totals z*[j,k] to 8 independent slot solvers | 999.313573 | 999.313573 | 0.0 |
| A: θ = 1 exact quota partition (largest remainder on the same Ad weights, Σk Lk[j,k] = L[j] exactly), joint vs 8 independent slot solvers | 951.590231 | 951.590231 | 1.1e-13 |

Failing the test does not mean the contract cannot be honored. It means that the daily cap is binding across slots for that category, so independent slot planners need a shared count. A particular score tensor can still admit a feasible slot optimum, and Control B shows that passing the optimal joint counts recovers the joint value.

Caveat: the code's ordinary θ = 1 rounded quotas (`round(L[j]·w_jk)`, clipped) satisfy Σk Lk[j,k] = L[j] for only **39 of 182** categories (total quota 1507 vs ΣL 1611), so an exact-partition construction (as in Definition 7's largest-remainder reading) is required to test the redundancy claim. This is why Corollary 1(b) states the identity as a premise. In 10.2 Proposition 2 states the effective-cap condition directly in terms of Lk[j,k] and the number of servers with Lak[i,k] > 0. Exact integer apportionment is the special case where the slot quotas partition L[j] exactly. Corollary 2 bounds the loss when quotas are tightened.

**Reading Proposition 2 as an operational rule.** Take one category in one slot. Its quota Lk[j,k] says how many placements the pacing team permits, and the count of servers with Lak[i,k] > 0 says how many servers can physically take that category. The slot can deliver no more than the smaller of the two. Sum that effective ceiling over the eight slots and compare it with the daily budget L[j]. If the sum stays within L[j], each slot planner can optimize locally and the eight plans automatically respect the daily cap, so decentralization is lossless. If the sum exceeds L[j], there exists a locally valid set of slot plans that overspends the daily cap, so the daily budget binds across slots and independent planners need a shared counter. Failing the test is a statement about coupling, not about contract infeasibility: the joint architecture still serves the category and Control B shows that passing the optimal joint slot counts recovers the joint value. The necessity argument leaves all other categories unserved and assumes only upper bounds, so minimum deliveries, coupled fairness constraints or cross-slot server limits require a separate argument.

**Proposition 2 test on the same instance.** For each category j the test sums, over the eight slots, the smaller of its slot quota Lk[j,k] and the number of servers with positive capacity Lak[i,k] > 0, and compares that sum against its daily budget L[j]. At θ = 1.5 (the reference Lk) only 6 of 182 categories pass at every ramp point (t = 1..50, largest excess 7), so the daily cap binds across slots for 176 categories. At θ = 1 under an exact integer apportionment (Σk Lk[j,k] = L[j]) all 182 pass by construction, and the eight independent slot flows recover the joint value (control A above).

## S3. No-bypass guaranteed-volume admission test across the 14 ramp points (uniform, m = 100)

F = ΣL[j] = 1611; Fmax = max s–t flow without bypass; cut = minimum s–t cut capacity.

| t | F | Fmax | Shortfall | Min cut | Categories with shortfall | Max category shortfall |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1611 | 800 | 811 | 800 | 182 | 10 |
| 5 | 1611 | 880 | 731 | 880 | 182 | 10 |
| 9 | 1611 | 960 | 651 | 960 | 182 | 8 |
| 13 | 1611 | 1040 | 571 | 1040 | 182 | 9 |
| 17 | 1611 | 1120 | 491 | 1120 | 182 | 10 |
| 21 | 1611 | 1200 | 411 | 1200 | 181 | 7 |
| 25 | 1611 | 1280 | 331 | 1280 | 97 | 8 |
| 29 | 1611 | 1360 | 251 | 1360 | 79 | 6 |
| 33 | 1611 | 1440 | 171 | 1440 | 95 | 5 |
| 37 | 1611 | 1520 | 91 | 1520 | 54 | 5 |
| 41 | 1611 | 1596 | 15 | 1596 | 9 | 3 |
| 45 | 1611 | 1603 | 8 | 1603 | 6 | 2 |
| 49 | 1611 | 1603 | 8 | 1603 | 6 | 2 |
| 50 | 1611 | 1603 | 8 | 1603 | 6 | 2 |

Interpretation: the uniform instance is never strictly guaranteed-volume feasible across the ramp: early the total ramp capacity is below F, and at high t a residual 8-unit shortfall remains because five categories have zero per-slot quota (budgets 1,2,1,2,1) and one two-unit category has only one slot quota. The effective feasible ceiling is 1603, matching the 100% fulfilment basis of Table III (1603/1603); relative to absolute ΣL = 1611 the joint plan delivers 99.5%. Hence best-effort utility under caps is the appropriate service definition; guaranteed-volume admission is a separate test and fails on 8 units here.

## S4. Stopping-point bounds vs recovered plans

### LR ladder (archived `results_lr_rounds`; 8-layout average; recover='seq'; t = 50; LP relaxation/JOA value = 1168.2)

| Rounds | Recovered σ | LR dual bound | Dual gap over JOA |
|---:|---:|---:|---:|
| 10 | 1023.8 | 69,467.0 | 5,846% |
| 50 | 1023.8 | 39,735.1 | 3,301% |
| 100 | 1023.8 | 19,541.5 | 1,573% |
| 300 | 1023.8 | 1,343.3 | 15.0% |
| 1000 | 1023.8 | 1,236.7 | 5.9% |
| 3000 | 1023.8 | 1,222.8 | 4.7% |

At t = 1 the same pattern holds (recovered 674.6 throughout; bound 69,389.9 → 699.2 vs LP 687.1). The dual bound tightens by ~57× while the sequential recovered score does not move (12.4% loss at t = 50); this supports the claim that the residual loss is in primal recovery, not subgradient convergence. At 3000 rounds the dual bound still sits 4.7% above the optimum, so convergence alone has not closed it.

### CG at t = 50 (uniform, fresh run, R rounds): recovered score and restricted-master bound
JOA = 1170.11. CG recovered: R=1 1153.90 (−1.38%), R=5 1154.27 (−1.35%), R=10 1154.47 (−1.33%), R=30 1165.84 (−0.37%). The restricted master is a lower bound that rises with R (591.22, 960.34, 1124.46, 1167.56) and is reported alongside the recovered score in S10. The t = 50 label follows the iteration index it = 49, the same convention as S9 and Table VII.

## S5. Synthetic forecast-noise sensitivity (uniform, m = 100, t = 49; cell-wise multiplicative noise U[1−δ,1+δ], seeds 101/202; SP/EP re-solved on noisy Q)

| δ | SP loss range | EP loss range | Ranking |
|---:|---:|---:|---|
| 5% | 7.49–7.52% | 6.83–6.85% | JOA first, EP ahead of SP |
| 10% | 9.31–9.38% | 8.40–8.59% | JOA first, EP ahead of SP |
| 15% | 10.89–11.14% | 10.03–10.04% | JOA first, EP ahead of SP |

Absolute JOA σ rises under i.i.d. cell noise (optimizer exploits noise), so loss levels are not comparable across δ; the robust point is that both rule losses increase with δ (about 6.8% to 11.1%) and the architecture ordering is unchanged. The rule quotas are capped by Lk and the remaining day is completed by exact flow, as in the main text. CG/LR were not re-solved under noise. No field/held-out service trace was available; this is a synthetic forecast-error proxy only.

## S6. Adaptation pseudocode, rate-card input, tie-breaking and recovery rules

Notation: J categories, m servers, K=8 slots, D_k = demand profile [0.75, 0.60, 0.50, 0.70, 0.85, 1.00, 0.90, 0.45]. All methods see same Q,L,Lk,Lak and same instance.

- **SP (rate-card quota, adapted from guaranteed-delivery booking [21],[22],[48])**: for each j, `w[j,k] = max(Qbar[j,k],1e-6)/D_k`; normalize w[j,:]; `raw = TB[j]*w[j,:]`; `buy[j,:] = floor(raw)` then distribute remaining units to largest fractional parts (ties by k order); cap `buy[j,k] <- min(Lk[j,k], buy[j,k])`. Lock cells `(i,j,k)` by descending Qbar[i,j] within each k subject to `Σ_j T[i,j,k] ≤ Lak[i,k]`, `Σ_i T[i,j,k] ≤ buy[j,k]`, `Σ_k T[i,j,k] ≤ TB[j]`; then greedy top-up by Q[i,j,k] subject to Lk,Lak,TB.
- **EP (even pacing, adapted from [23])**: `buy[j,k] = floor(TB[j]/K)` plus one extra to slots k < TB[j] mod K, then cap `buy[j,k] <- min(Lk[j,k], buy[j,k])`. Fill/top-up as SP but with even quota.
- **Traffic-weighted EP (adapted from Dündar et al. [23])**: replaces the even quota with a demand-weighted quota. Let `d = [0.75, 0.60, 0.50, 0.70, 0.85, 1.00, 0.90, 0.45]` be the eight-slot traffic profile and `w = d / sum(d)`. For each category j, set `raw = TB[j]*w`, `b = floor(raw)`, then distribute the `TB[j] − sum(b)` remaining units to the slots with the largest fractional remainders `raw[k] − b[k]` (Hamilton largest-remainder rule, ties by increasing k), giving the quota matrix `Ltw[j,k]`. Initial fill `T0`: within each slot k, sort (j,i) pairs by descending `Qbar[i,j]` (ties by larger i, then larger j) and fill under `La[i,k]`, `TC[i]`, `TB[j]` and `Ltw[j,k]`. Recovery: `T = greedy_fill(T0, Q, L, La, TB, TC)`, ranking remaining cells by `Q[i,j,k]` subject to `Lk`, `Lak` and `TB`. Ties break by deterministic array order (server–category–slot lexicographic). Its quota is also capped by Lk. Under the 10.2 capped exact-flow cell-lock protocol the variant scores 929.3 on the uniform m = 100 instance, 5.7% below JOA instead of 6.6% for even EP, leaving the architecture ordering unchanged.
- **CG [8]**: initialize one column per ad (greedy all-day plan); master LP has one convexity row per ad plus column capacity rows C1/C3/C4 (dual prices π, ν); pricing: for each ad sort cells by `Q[i,j,k] − π[i,k] − ν[i,j]` descending, greedily build a column until Lk/TB exhausted; add best column; iterate R rounds (R=5 reported). Integerization: take highest master weight column per ad (ties by smaller column index), repair C1/C4 by deleting lowest-Q cells, then greedy refill (ties by lexicographic (i,j,k) order). Four finish candidates (dual-price / raw-score, per-slot, pattern) and pick highest σ.
- **LR [9]**: multipliers π≥0 (server-slot), ρ≥0 (category-slot quota), λ≥0 (daily budget), μ≥0 (server total); subgradient step `c0/(||g||√(t+1))`, c0=0.2, 3000 steps reported (best multipliers tracked). Recovery by price-corrected per-slot sort of `v=Q−π−ρ−λ−μ` (or sequential/whole-day column recovery for Table VII ablations). Ties by cell array order.
- **Tie-breaking** throughout is deterministic by array order (server–category–slot lexicographic), never randomized; all outputs hence reproducible from seed 2222 (data) and fixed solver settings (Table II).

## S7. Snapshot, reproducibility notes and limitations

1. **ΣL vs effective ceiling (resolved, not a snapshot conflict)**: `data/L_values.csv` 1286 ×1.25 rounded gives ΣL = 1611, but `Lk` leaves five categories with total quota zero (TB 1,2,1,2,1 = 7) and one category short by 1, so the effective deliverable ceiling is 1603 (verified: alloc=1603 for t≥45 and no-bypass max-flow=1603). Table III fulfilment uses this 1603 ceiling; absolute delivery is 99.5% of ΣL. The 0.012% JOA difference (985.56 vs the pre-unification archived 985.44) is code-version drift, not data.
2. **LR ladder** S4 uses archived `results_lr_rounds` with `recover='seq'` (8-layout average); it is not the same 8-layout average row as Table VII's recovery protocols. Use as stopping-point evidence only.
3. **CG bound ladder**: the restricted master solved after R pricing rounds is a lower bound that rises toward the certified optimum JOA (S10, R = 1, 5, 10, 30). Reporting it beside the recovered score separates finite-pool loss from primal-recovery loss. The full master LP equals the integer optimum JOA by Proposition 1 and is the valid upper bound.
4. **Table VII full-ramp** is now replicated in S9 (LR = 8-layout average; CG = uniform layout only; see S9 caveat). S8 re-times CG/LR at t=25 only (3 repeats).
5. **No held-out field trace**; S5 is synthetic i.i.d. cell noise only. No user-response/revenue validation.
6. **Reproducibility package**: code, instance files and generated CSVs behind S1–S10 are available at https://github.com/KaizheZeng/experiment.
7. **Tenrec subset and field audit (data provenance)**. The source file `data/cold_data_0.3.csv` holds 2,706,528 interaction rows and 20 columns. Two fields identify the **article** subset of Tenrec (Yuan et al., NeurIPS Datasets and Benchmarks 2021, Section 2): `comment_count` and `read_percentage`, both listed for article records, whereas the video subset has timestamps removed and does not carry `read_percentage`. No video-only field is used and no raw interaction timestamp enters the pipeline. The experiments therefore use a static historical aggregate of the Tenrec article subset, not a video trace. Six indicators enter entropy weighting and TOPSIS in `(2)analysis_广告.py` and `(3)topsis_广告.py`: `click_count`, `like_count`, `comment_count`, `read_time`, plus the derived ratios `like_ratio = like_count/(click_count + ε)` and `comment_ratio = comment_count/(click_count + ε)`. Missing values in `read_percentage` and `read_time` are mean-imputed during cleaning, but `read_percentage` itself is not a scoring feature. Article-side and user-profile fields (`gender`, `age`, `item_score1`, `item_score2`, `item_score3`, `read`, `share`, `like`, `follow`, `favorite`, `click`) are unused. Rows with `category_first = 0` and second-level categories with fewer than 1,000 interactions are dropped, leaving 182 second-level categories. Interactions are split across ten base servers by a weighted random partition (seed 6666, normalized weights), which supplies the ten base-server play ratios; larger fleets m ∈ {10, 20, 40, 60, 80, 100} are built by cloning these base servers with multiplicative noise U[0.85, 1.15]. The eight-slot traffic profile is `d = [0.75, 0.60, 0.50, 0.70, 0.85, 1.00, 0.90, 0.45]` (also used by the traffic-weighted EP variant in S6), with peak amplification θ ∈ [1.0, 2.5] and one or two peak slots per ad. Entropy weighting and TOPSIS normalize the six indicators to Q[i,j] ∈ [0,1], from which the static three-way tensor Q[i,j,k] is constructed before any decision is made and shared by all methods. Contracted volumes L[j] are integers in 1–12: each starts from a `Beta(4, 2)` draw on [1, 10] plus normal noise of standard deviation 0.8, is clipped and rounded, then multiplied by `AD_BUDGET_SCALE = 1.25` and rounded again, and a floor keeps at least three categories at each of 1 and 2 (ΣL = 1611, effective ceiling 1603 as in item 1 above); slot quotas Lk[j,k] use largest-remainder allocation with `LJK_EXPAND = 1.5`, and server-slot capacity is Lak[i,k]. All inputs are simulated or derived from historical aggregates. There is no field trace, no user response, no revenue and no held-out day; S5 is a synthetic cell-wise forecast-noise proxy only.
8. **10.2 min-cap revision**: every rule quota is capped by Lk[j,k]; the cap binds on 15 (SP), 26 (EP) and 24 (traffic-weighted EP) of 1456 (j,k) entries by one unit. Tables III–V and VIII, S1 and S5 were recomputed from `results_mincap_20261227/`. Table VIII now averages ten seeds per layout (2222–6666 and 7777–12121) and reports seed-level paired losses and a t interval; S11 lists the ten-seed table and the budget-vector draw robustness, S12 reports five held-out interaction splits, and S1(b) reports the slot-resolved cell-lock tier under capped quotas.


## S8. Same-batch timing for Table VI (m = 100 uniform, t = 25, 3 repeats, pinned to P-cores)

All rows were timed on the same day, on one machine (i5-13490F, 6 P-cores + 4 E-cores), single thread, with the process pinned to the P-cores (logical CPUs 0–11). Median [min–max] seconds over 3 repeats on the current instance (JOA sigma at t=25 = 999.3136). The Loss column is the t = 25 point gap to JOA after the stated recovery, while Table VI keeps the fourteen-point time average.

| Method / setting | Time median (s) | Range | Loss at t=25 |
|---|---:|---:|---:|
| JOA MILP, CBC (PuLP) | 6.42 | 6.31–6.51 | 0.00% |
| JOA MILP, HiGHS (SciPy milp) | 5.61 | 5.57–5.67 | 0.00% |
| JOA LP, CBC | 4.81 | 4.62–4.91 | 0.00% |
| JOA LP, HiGHS (SciPy linprog) | 1.59 | 1.56–1.62 | 0.00% |
| JOA Flow, OR-Tools 9.15 SimpleMinCostFlow | 0.33 | 0.32–0.34 | 0.00% |
| CG, R = 1 | 10.45 | 10.33–10.46 | 2.43% |
| CG, R = 5 | 15.40 | 15.29–15.55 | 2.23% |
| CG, R = 10 | 31.11 | 31.08–31.13 | 1.62% |
| LR, 300 steps | 4.09 | 4.08–4.14 | 1.37% |
| LR, 3000 steps | 10.53 | 10.42–10.54 | 0.55% |
| CP-SAT (OR-Tools 9.15, 1 worker, single run) | 31.7 (29.1 solve + 2.6 build) | — | 0.00% |

Notes. (1) Every solver reaches the same optimum 999.3136, so the table compares time only. (2) The same script on the same instance is 1.5–2x slower when it is not pinned to P-cores or when background load is present (for example flow 0.83 s, CBC MILP 11.16 s, LP HiGHS 2.89 s in an earlier batch). Table VI and this table report one same-batch set and are never mixed across batches. The ordering and the relative advantage of the flow form are the same in both batches. (3) HiGHS MILP solves the integer model to optimality in 5.61 s, so replacing CBC by a newer MILP solver does not change the comparison. (4) CP-SAT is a constraint-programming solver, not an MILP solver, and is reported only as an additional general-purpose baseline. (5) Environment: Python 3.10.18, PuLP 3.0.2 / CBC 2.10.3, OR-Tools 9.15.6755, SciPy 1.15.3. LR raw sigma 967.10 at 3000 steps rises to 993.87 after greedy top-up, and its 300-step raw 376.02 rises to 985.63. CG top-up changes nothing at these settings.

## S9. Table VII protocol losses across all 14 ramp points (m = 100)

**Why this is not a second axis, and how it differs from ρ in Fig. 5(a).** On the canonical ramp with fixed fleet m = 100, total capacity is deterministic, Cap_t = 800 + 20(t−1), so the *instantaneous* ratio ρ_t = Cap_t / ΣL (ΣL = 1611; effective ceiling 1603) runs 0.50 → 1.11 as t runs 1 → 50. Along this path t and ρ_t are one-to-one; t is not a design parameter. Fig. 5(a)'s ρ is a *different* quantity: it fixes the end-of-ramp ratio ρ_50 = Cap_50 / ΣL by rescaling the whole ramp slope c in Cap_t = 800 + c(t−1) (ρ_50 = 0.53 corresponds to c ≈ 1.0, ρ_50 = 1.26 to c ≈ 25), so it changes how fast capacity arrives relative to the budget over the whole day. S9 below is a **within-ramp diagnostic on one nested canonical trajectory**: it asks where along the 50 arrivals the Table VII protocol gaps are largest, not how a new factor moves performance. Differences across t are descriptive (not an independent sample or treatment); the peak at t = 41 coincides with Cap_41 = 1600 ≈ the effective ceiling 1603, i.e. the budget-binding knee. No cross-t averaging with Table VII (t = 49) is implied.

LR rows: eight-layout average (same basis as Table VII); CG rows: uniform layout only (single of eight; at t = 49 matches the eight-layout number to 0.75 pt for slot+dual, 0.2 pt for slot+raw, 0.1 pt for pattern+raw). Loss = 100 × (JOA − protocol) / JOA (%). Data: `tableVII_ramp_20261221.csv`.

| t | LR sequential | LR whole-day best | LR price | CG slot+dual | CG slot+raw | CG pattern+raw |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.84 | 1.35 | 1.36 | 26.86 | 2.15 | 4.78 |
| 5 | 2.57 | 1.95 | 1.40 | 27.88 | 2.87 | 4.24 |
| 9 | 2.91 | 2.36 | 1.42 | 25.78 | 3.53 | 3.02 |
| 13 | 3.47 | 2.87 | 1.20 | 25.61 | 3.75 | 3.06 |
| 17 | 3.90 | 3.10 | 0.89 | 25.50 | 4.34 | 2.72 |
| 21 | 4.34 | 3.33 | 0.75 | 25.07 | 3.67 | 2.24 |
| 25 | 5.89 | 3.50 | 0.50 | 24.36 | 5.06 | 2.23 |
| 29 | 7.77 | 3.54 | 0.37 | 23.88 | 6.63 | 1.88 |
| 33 | 9.82 | 4.42 | 0.42 | 24.92 | 8.07 | 1.84 |
| 37 | 11.63 | 5.58 | 0.36 | 23.46 | 10.77 | 1.65 |
| 41 | 13.57 | 6.34 | 0.65 | 25.15 | 13.38 | 2.73 |
| 45 | 13.25 | 5.06 | 0.41 | 23.47 | 12.67 | 1.77 |
| 49 | 12.54 | 3.90 | 0.65 | 20.55 | 12.71 | 1.10 |
| 50 | 12.36 | 3.34 | 0.68 | 20.78 | 12.46 | 1.35 |

Reading: the protocol ordering (price < whole-day best < sequential; pattern+raw < slot+raw < slot+dual) holds at every ramp point; the absolute loss peaks mid-ramp (t = 41–45) when capacity has been released enough that poor recovery leaves more value on the table, then declines at the saturated end. Table VII's t = 49 snapshot sits near that peak, not at a special worst case. LR sequential at t = 49 = 12.54 (Table VII prints 12.6) and whole-day best = 3.90 (prints 3.9), confirming the probe reproduces the table to rounding. Note CG uniform vs 8-layout t = 49 differences of up to 0.75 pt mean the CG rows are a single-layout ramp, not an 8-layout average.

## S10. CG restricted-master LP bound vs recovered score (t = 50 uniform, R = 1, 5, 10, 30)

The assignment polytope is integral (Proposition 1), so the full master LP equals the integer optimum JOA = 1170.11. This is the certified upper bound and is common to all stopping points. The restricted master solved after R pricing rounds is a **lower** bound that rises toward JOA. Reporting both at each stopping point separates the finite-pool loss from the primal-recovery loss, as requested in the audit checklist. The t = 50 label follows the iteration index it = 49, the same convention as S9 and Table VII.

| R | Restricted-master LP bound (lower) | Bound gap to JOA | Recovered σ | Recovery gap to JOA |
|---:|---:|---:|---:|---:|
| 1 | 591.22 | 49.47% | 1153.90 | 1.38% |
| 5 | 960.34 | 17.93% | 1154.27 | 1.35% |
| 10 | 1124.46 | 3.90% | 1154.47 | 1.33% |
| 30 | 1167.56 | 0.22% | 1165.84 | 0.37% |

The two gap columns isolate three loss sources. The bound gap, JOA minus the restricted-master bound, is the finite-pool loss from columns not yet generated. It falls from 49.47% at R = 1 to 3.90% at R = 10 and 0.22% at R = 30. The recovery gap, JOA minus the recovered σ, adds the highest-weight-column selection loss and the greedy-repair loss. It stays at 1.33–1.38% for R = 1–10 and drops to 0.37% at R = 30, so a larger priced pool improves primal recovery as well as the bound. Recovered scores are feasible placements and are the values compared across protocols in S9.

## S11. Ten-seed Table VIII and budget-vector draw robustness

### Ten-seed Table VIII (m = 100, eight layouts, fourteen ramp points, min-cap exact flow)

Seeds 2222, 3333, 4444, 5555, 6666, 7777, 8888, 9999, 11111 and 12121; 80 instances. Per-seed mean paired losses (%):

| Seed | CG | LR | SP | EP |
|---:|---:|---:|---:|---:|
| 2222 | 2.31 | 0.72 | 7.48 | 7.34 |
| 3333 | 2.14 | 0.77 | 7.13 | 7.06 |
| 4444 | 2.35 | 0.77 | 6.98 | 7.15 |
| 5555 | 2.14 | 0.78 | 7.18 | 7.28 |
| 6666 | 2.44 | 0.78 | 7.08 | 7.08 |
| 7777 | 2.53 | 0.76 | 7.57 | 7.45 |
| 8888 | 2.49 | 0.78 | 6.97 | 7.11 |
| 9999 | 2.61 | 0.78 | 7.51 | 7.37 |
| 11111 | 2.45 | 0.69 | 7.31 | 7.24 |
| 12121 | 2.36 | 0.74 | 7.29 | 7.25 |

Ten-seed means (CI = mean ± t0.975,9·SD/√10 on seed-level losses): JOA 985.96 / 0.00% / — / 100.0% (80/80); CG 962.49 / 2.38% / ±0.11 / 99.9% (39/80); LR 978.52 / 0.76% / ±0.02 / 100.0% (78/80); SP 914.51 / 7.25% / ±0.16 / 98.7% (0/80); EP 914.69 / 7.23% / ±0.09 / 98.9% (0/80). JOA > LR > CG > max(SP, EP) holds in all 80 instances. Standard deviations of the ten seed-level mean losses are 0.155 (CG), 0.031 (LR), 0.218 (SP) and 0.132 (EP); the smallest per-instance JOA–LR loss is 0.52 points.

### Budget-vector draws (uniform, m = 100, fourteen points, min-cap exact flow)

Five new L vectors use the same generator as `data/L_values.csv` (Beta(4,2) on [1,10], N(0,0.8), clip/round, floor at 1 and 2, ×1.25, round) with seeds 101, 202, 303, 404, 505. Scaled budgets ΣL range 1537–1622 versus the baseline 1611.

| L seed | ΣL | JOA mean σ | CG loss | LR loss | SP loss | EP loss |
|---:|---:|---:|---:|---:|---:|---:|
| 101 | 1537 | 962.23 | 2.17% | 0.65% | 6.59% | 6.29% |
| 202 | 1586 | 970.70 | 2.14% | 0.71% | 6.52% | 6.50% |
| 303 | 1547 | 964.80 | 2.08% | 0.74% | 6.20% | 6.05% |
| 404 | 1622 | 978.26 | 2.16% | 0.69% | 6.75% | 6.61% |
| 505 | 1592 | 972.95 | 2.17% | 0.66% | 6.39% | 6.48% |
| baseline | 1611 | 985.56 | 2.31% | 0.72% | 6.74% | 6.64% |

Across the five draws the loss ranges are CG 2.08–2.17%, LR 0.65–0.74%, SP 6.20–6.75% and EP 6.05–6.61%; the ordering JOA > LR > CG > max(SP, EP) holds in 5/5 draws, with EP ahead of SP in 4/5 (practice rules statistically tied).

## S12. Held-out interaction split of the Tenrec article data

Design: the ten base-server files `data/split_data/split_data_part_{1..10}.csv` (seed 6666) are split five times (split seeds 2026–2030), stratified by `category_second`, into 70% training and 30% held-out rows, with the same row filters as the main pipeline (`category_first != 0`, `click_count >= 10`). Per server, MinMax scalers, six-feature entropy weights, and TOPSIS ideal/anti-ideal points are fitted on training rows only and applied unchanged to the held-out rows; `Q_jk`, `S_ik`, `L` and `La` are held fixed at the main instance, so only the server–category score `Q_ij` changes. Evaluation is uniform m=100, 14 ramp points, min-cap exact-flow protocol. No timestamps exist in the data: this is a cross-sectional held-out split, not a temporal hold-out.

Score agreement (Q_train vs Q_test, per server): mean Spearman 0.9934 (per-server 0.9733–0.9978; split means 0.9932–0.9937); Pearson 0.8585–0.9959.

| Split | Train CG / LR / SP / EP | Fixed-plan test CG / LR / SP / EP | Oracle test CG / LR / SP / EP | JOA self-loss |
|---:|---|---|---|---:|
| 2026 | 2.45 / 0.69 / 7.57 / 7.47% | 2.26 / 0.70 / 7.02 / 6.95% | 2.57 / 0.65 / 7.48 / 7.42% | 0.81% |
| 2027 | 2.76 / 0.73 / 8.50 / 8.46% | 2.65 / 0.74 / 8.11 / 8.08% | 2.86 / 0.67 / 8.45 / 8.39% | 0.50% |
| 2028 | 2.46 / 0.68 / 7.85 / 7.71% | 2.42 / 0.70 / 7.40 / 7.30% | 2.64 / 0.67 / 7.79 / 7.75% | 0.71% |
| 2029 | 2.35 / 0.71 / 7.37 / 7.29% | 2.21 / 0.73 / 6.92 / 6.87% | 2.49 / 0.64 / 7.29 / 7.20% | 0.77% |
| 2030 | 2.49 / 0.68 / 7.46 / 7.43% | 2.32 / 0.69 / 7.05 / 7.02% | 2.49 / 0.64 / 7.29 / 7.23% | 0.65% |

`Train` = losses on the training score tensor; `Fixed-plan test` = plans selected on training scores and scored unchanged on the held-out tensor (loss relative to the training-fitted JOA plan on the same tensor); `Oracle test` = all methods re-optimized on the held-out tensor. Fixed-plan losses stay within 0.54 percentage points of the training losses in every split; the order JOA > LR > CG > max(SP, EP) holds in 5/5 fixed-plan splits and 5/5 oracle splits; JOA's own plan loses 0.50–0.81% of the oracle test score because the score tensor changes. This is a real held-out score-estimation check, not a field trace: revenue, user response and temporal drift remain unobserved.

## S13. Half-real budget vector (real Tenrec category frequencies)

The 182 daily budgets L[j] in the main tables come from the Beta(4,2) draw of Section IV-A. As a robustness check, the same 182 budget values (same multiset, sum 1611) are re-assigned by real interaction frequency. The 182 category_second values are counted in the Tenrec article sample (cold_data_0.3.csv, 2,702,460 records, frequencies from 1,020 to 125,559), and the lowest-frequency category receives the smallest budget while the highest receives the largest. Everything else is unchanged: Q, capacities, quota rules, min-cap protocol, uniform layout, m = 100, 14 ramp points.

| Method | Loss vs JOA (%) |
|---|---:|
| JOA (14-point mean 1018.18) | 0.00 |
| LR, 3000 steps | 0.78 |
| CG, 5 rounds | 2.16 |
| SP, combined / quota-only / cell-only | 13.07 / 11.79 / 6.82 |
| EP, combined / quota-only / cell-only | 15.73 / 14.43 / 6.82 |

The ordering JOA > LR > CG > max(SP, EP) is preserved. At t = 50 the delivered volume is 1602 (JOA), 1439 (SP combined), 1329 (EP combined), 1588 (SP cell-only) and 1587 (EP cell-only), against 1603 for the original budget vector. This checks the assignment of budgets to categories, not the score tensor, which is already built from the same Tenrec interactions.
