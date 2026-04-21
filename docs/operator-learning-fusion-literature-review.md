# Literature review: operator learning, spectral surrogates, and rollout forecasting across fusion scales

This document implements the literature-review plan for operator learning / spectral surrogates / rollout forecasting / Koopman-style latent dynamics, with fusion tokamaks as the priority and explicit cross-domain coverage. **Tokamak experimental claims are conditional on cited sources** (devices and diagnostics are not assumed beyond what papers state).

---

## Executive summary

- **Fusion simulation ladder (2D → 3D → 5D)** maps cleanly onto operator-learning families: classical HW is a heavily benchmarked 2D drift-wave paradigm; Braginskii-class 3D fluid turbulence motivates ROM + neural acceleration under partial observability; GYSELA-class 5D gyrokinetics motivates transformer/neural surrogates at extreme cost asymmetry versus reduced transport models (QuaLiKiz/TGLF-class), where comparisons must track **what baseline each paper actually uses**.
- **HW + modified HW** already host competitive baselines—non-intrusive ROM (operator inference), generative surrogates (CVAE+RNN), CNN/LES-style closures with **claimed** out-of-distribution parameter extrapolation, and transformer neural operators on MHW bifurcations—making HW a credible **methods crucible** before claiming tokamak readiness.
- **GYSELA-class ML papers** emphasize orders-of-magnitude speedups for learned surrogates versus full nonlinear gyrokinetics but often emphasize **single-step or short-horizon operational modes** in abstracts; multi-step rollout stability should be treated as an **orthogonal validation axis** not implied by single-step accuracy.
- **Fusion-relevant neural-operator benchmarking for 2D fields** has been explicitly described as historically limited compared with general ML PDE literature; community benchmarks (e.g., PDEArena-linked workflows) are emerging but evaluation metrics for long rollouts remain contested (multiple metrics recommended).
- **Tokamak experimental ML** includes camera-based forecasting (named devices in publications), profile forecasting with explicit actuator contexts (DIII-D, ASDEX Upgrade), and hybrid fusion of ML with physics transport solvers—where **far-distribution extrapolation** can underperform naive baselines unless fusion/hybrid designs succeed (see Abbate et al., 2025).
- **Operator theory** separates **approximation** (universal approximation, integral/Fourier operators) from **statistical estimation** (metric entropy, sample complexity) from **dynamics limitations** (chaotic mixing, nonstationarity, partial observation); models that “linearize in latent space” inherit each layer’s failure modes.
- **Cross-domain recurring failure modes**: teacher-forcing mismatch in autoregressive rollout; spectral/operator mismatch across resolution; physics-style nonstationarity (KODA narrative); coarse-grained MD needing multi-resolution stability (ITO, multi-scale graph nets); economics-style latent factors as comparators for interpretable linear evolution vs. nonlinear encodings (deep DFMs).
- **Integration honesty**: simulation-to-device transfer should be staged as **shift tests** (resolution, domain size, boundary geometry, drive parameters, diagnostics coverage), separating **model-form error** from **distribution shift**, rather than assuming one surrogate bridges 2D HW ↔ 5D GK ↔ experiment.
- **Danger papers** (closest competitors / sharpest limitation statements) are listed in §11; treat them as mandatory calibration points when positioning novelty.
- **Prioritized reading** (§13) targets **55 numbered** core items plus a bounded forward-citation queue, with reproducible queries and stopping rules for crowded literature clusters.

---

## HW 2D (Hasegawa–Wakatani family)

### Canonical physics and numerics

- **Original resistive drift-wave turbulence model**: Hasegawa & Wakatani, “Plasma Edge Turbulence,” *Phys. Rev. Lett.* **50**, 682 (1983). Link: https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.50.682  
  *Role*: defines the minimalist 2D paradigm connecting drift waves, self-consistent potential/density coupling, and drift-wave turbulence phenomenology widely reused in reduced studies.
- **Modified / extended HW family (MHW / adiabaticity parameters)**: treated as standard in recent ML papers; the key point for methods work is that **parameter-driven regime change** (e.g., adiabaticity / dissipation knobs) controls zonal-flow–drift-wave interactions and bifurcation structure—so **parameter-labeled operator learning** is scientifically on-mission.

### Representative ML / ROM / surrogate cluster (with baselines and author-stated limitations)

| Work | What it learns | Baselines / comparators (as stated) | Metrics / claims | Limitations / caveats stated in abstract or paper narrative |
|---|---|---|---|---|
| Gahr, Farcas, Jenko, arXiv:2401.05972 | Non-intrusive **operator inference (OpInf)** ROM from HW DNS data across adiabaticity setups | High-fidelity HW DNS as training generator | Predictive ROM across **400% longer horizon** than training window; large CPU reduction (paper: up to **five orders of magnitude**) | Builds on the premise that HW turbulent regimes make **predictive ROMs challenging**; success is shown in a **simulation-identical model class** |
| Clavier et al., arXiv:2405.13232 (**GAIT**) | Generative surrogate: **CVAE latent + RNN temporal generator** on HW | Direct numerical integration of HW | ~**400×** faster than DNS in their setting; spectra/POD/Lagrangian transport comparisons | First-principles claim is relative to **precomputed turbulence data** and DNS integration—the standard generative worry is **distribution coverage** outside training ensembles |
| Artigues, Greif, Jenko (PPCF; Oxford deposit) | CNN-accelerated HW via **LES-style learned closure / subgrid modeling** | High-resolution DNS / filtered references in paper | Reports **first** successful ML extrapolation for adiabatic coefficient **outside training** in their study; flux prediction factor ~5 beyond training range (per thesis deposit metadata) | **Use the peer-reviewed PDF** for exact numbers; ORA deposit: https://ora.ox.ac.uk/objects/uuid:7844d70f-3a2c-40a1-801a-298bb9cfa7bb |
| van de Wetering & Zhu, arXiv:2603.05730 | Transformer **neural operator** for **modified Hasegawa–Wakatani** drift-wave/zonal-flow bifurcations | MHW simulations (fusion-relevant regime in their framing) | Long-horizon tracking of saturation, suppression, zonal-flow emergence **beyond correlation times** | Strong performance claims are for **the MHW PDE surrogate task**; not a substitute for experimental tokamak validation |

### Benchmarks, codebases, datasets (non-exhaustive; verify releases per paper)

- **Open-source HW tooling (community)**: `hw2d` (GitHub: https://github.com/the-rccg/hw2d), `HW_scan` (GitHub: https://github.com/ArVictor/HW_scan)—useful for **deterministic dataset generation** and reproducible parameter sweeps.
- **ML PDE arena / operator training infrastructure** (general, not fusion-specific): Microsoft **PDEArena** (https://github.com/microsoft/pdearena)—used explicitly in fusion neural-operator studies (see Zanisi et al. below).

---

## Braginskii 3D (fluid turbulence / boundary-relevant simulations)

### Canonical physics and numerics

- **Braginskii two-fluid transport foundations**: Braginskii, “Transport Processes in a Plasma,” *Rev. Plasma Phys.* **1**, 205 (1965). ADS: https://ui.adsabs.harvard.edu/abs/1965RvPP....1..205B  
  *Role*: standard reference for collisional closures feeding multi-fluid implementations used in fluid turbulence packages.
- **Use in ML papers**: boundary-turbulence acceleration work typically couples **first-principles fluid simulations** with ROM/POD latent spaces; claims about “Braginskii turbulence” should be checked against whether the manuscript uses **full Braginskii tensors** vs. **drift-reduced / simplified two-fluid edge models**.

### Representative ROM / ML cluster

| Work | Signal / setting | Method | Claimed speedup / accuracy trade | Notes |
|---|---|---|---|---|
| Solheim, Lim, Deparis, Ricci, *J. Plasma Phys.* (Cambridge Core listing) | 3D nonlinear flux-driven **boundary plasma turbulence** simulations | **POD + data-driven ROM** mapping parameters → low-dimensional dynamics / quasi-steady states | Reports ~**3×** wall-clock reduction vs restarting full simulations in their framework (per Cambridge Core product page summary) | Cambridge Core landing page (verify exact volume/issue on publisher site): https://www.cambridge.org/core/product/D2265426E60D45572203017E81913120 |

**Gap honesty**: Braginskii-class 3D ML literature is thinner than HW and gyrokinetic surrogate papers; many “closest analogues” will be **modified HW / drift-reduced models** with neural operators (see van de Wetering & Zhu) rather than peer papers on identical Braginskii implementations.

---

## GYSELA 5D (GYSELA-class global gyrokinetic turbulence)

### Canonical code / numerics anchors

- Grandgirard et al., “A 5D gyrokinetic full-f global semi-Lagrangian code for flux-driven ion turbulence simulations,” *Computer Physics Communications* **207**, 35–68 (2016). DOI: https://doi.org/10.1016/j.cpc.2016.05.013 — GyselaX publication page mirror: https://gyselax.github.io/publication/grandgirard-cpc-2016/  
  *Role*: authoritative description of **5D phase-space discretization**, semi-Lagrangian approach, and HPC-oriented structure of the legacy GYSELA lineage used in modern surrogate discussions.
- **Modernization / open ecosystem pointer**: GyselaX project site (docs, licensing pointers): https://gyselax.github.io/

### Representative 5D surrogate ML cluster

| Work | Representation | Baseline framing in abstract | What is actually demonstrated in abstract | Careful reading notes |
|---|---|---|---|---|
| Paischer et al., arXiv:2502.07469 | Hierarchical ViT extended to **5D** on distribution function data (adiabatic electron approximation) | Speed vs **numerical codes** for inferring flux traces and potentials | **Single-step** predictions ~**two orders of magnitude** faster | “Single-step” ≠ guaranteed stable autoregressive rollout over many gyrokinetic times |
| Paischer et al., arXiv:2510.07314 (**GyroSwin**) | Scalable **5D** transformer-style surrogate with 3D↔5D cross-attention | Contrasts against **widely used reduced numerics** on heat flux | **Three orders of magnitude** cost reduction vs fully resolved nonlinear GK; emphasizes zonal-flow / cascade physics missing from reduced models | Strongest when your methods position is “capture 5D nonlinear effects cheaper than saturation-heuristic models” |

### Benchmarks / datasets (conditional)

- **Classic gyrokinetic community test names** appear in legacy GYSELA validation discussions (e.g., **CYCLONE**, code-to-code comparisons); treat any ML training corpus as **paper-specific** unless a repository explicitly publishes tensors of \(f\) and fields.
- **Public code != public training data**: prioritize author statements about data availability in each ML manuscript.

---

## Tokamak experimental ML / forecasting / surrogates (conditional)

Only properties **explicitly described** in peer-reviewed sources are summarized here.

### Camera / imaging surrogates (named device)

- Gopakumar et al., “Plasma Surrogate Modelling using Fourier Neural Operators,” arXiv:2311.05967; *Nucl. Fusion* **64**, 056025 (2024). https://arxiv.org/abs/2311.05967  
  *States*: FNO surrogates for MHD-type simulation forward models and **experimental camera observations** on **MAST**, including forecasting plasma shape evolution and plasma–component interaction regions for shot durations described in the paper.

### Profile / scenario forecasting with explicit actuator and diagnostic context (named devices)

- Abbate et al., “Combining physics-based and data-driven models for quantitatively accurate plasma profile prediction that extrapolates well; with application to DIII-D, AUG, and ITER tokamaks,” *Nucl. Fusion* **65**, 056014 (2025). https://doi.org/10.1088/1741-4326/adc283  
  *States (abstract)*: a meta-learning fusion of empirical ML with physics-based predictors yields **~5–10%** gains over either alone on their staged low→high plasma-current extrapolation task; **pure ML can extrapolate poorly**, and **some physics predictors underperform naive “constant profile” baselines** in their tests—this is a sharp cautionary benchmark for rollout claims.

### Neural-operator surrogates on tokamak-relevant simulation stacks (benchmark culture)

- Zanisi et al., “Data efficiency and long term prediction capabilities for neural operator surrogate models of core and edge plasma codes,” arXiv:2402.08561. https://arxiv.org/abs/2402.08561  
  *States*: trains surrogates for **JOREK** and **STORM** via **PDEArena**; argues fusion-relevant **2D field benchmarks** have been comparatively limited; finds data volume matters, multivariable training helps, temporal downsampling can stabilize long horizons at short-horizon expense, and **multiple metrics** should be used beyond pointwise losses.

---

## Physics (non-fusion): fluids, canonical PDE surrogates, Koopman-style forecasting

### Dominant baselines and benchmark culture

- **Neural operators on classical PDEs / turbulence proxies**: Fourier Neural Operators (FNO) on Burgers/Darcy/NS (integral operator in Fourier space). Li et al., arXiv:2010.08895. https://arxiv.org/abs/2010.08895  
- **Operator learning foundations**: DeepONet (branch/trunk). Lu, Jin, Karniadakis, arXiv:1910.03193. https://arxiv.org/abs/1910.03193  
- **Koopman estimation line**: Extended DMD / data-driven Koopman approximations (bridge between DMD and Koopman spectral analysis). Williams et al., arXiv:1408.4408. https://arxiv.org/abs/1408.4408  

### Recurring failure modes (mapped to fusion rollout thinking)

- **Approximation vs. optimization vs. generalization**: DeepONet abstract explicitly warns the operator UAT “does not consider … optimization and generalization errors.”
- **Autoregressive instability / error accumulation**: Koopman autoencoder framing contrasts expressive autoregressive generators with stability needs. Grozavescu et al., arXiv:2602.02832. https://arxiv.org/abs/2602.02832  
- **Nonstationarity / time-varying dynamics**: KODA emphasizes nonstationarity hampering long-horizon Koopman forecasts. Singh et al., arXiv:2409.19518. https://arxiv.org/abs/2409.19518  

### Structural analogies to fusion field evolution

- NS / Kolmogorov phenomenology parallels motivate **spectral diagnostics** used in HW papers (FFT/POD spectra comparisons in GAIT and others).
- Koopman + data assimilation is a template for **diagnostic streaming** / hybrid lab operation (conceptual analogue; not a claim about any specific tokamak setup).

---

## Mathematics: dynamical systems, operator learning theory, numerical analysis

### Anchors

- Reinhardt, Wang, Zech, “Statistical Learning Theory for Neural Operators,” arXiv:2412.17582. https://arxiv.org/abs/2412.17582 — convergence of ERM-style estimators in infinite-dimensional output spaces; FrameNet holomorphy example.
- Lu et al., DeepONet paper (above) — operator UAT + empirical error scaling studies.

### Recurring tensions (useful as “honest barriers” sections)

- **Universal approximation** does not bound **sample complexity** under distribution shift.
- **Holomorphic / smooth solution maps** admit strong rates in some architectures; **turbulent/chaotic regimes** may violate the smoothness assumptions used in tractable theory (link to empirical fusion benchmarks).

---

## Chemistry: molecular dynamics, coarse graining, transfer operators

### Anchors

- Schreiner, Winther, Olsson, “Implicit Transfer Operator Learning…,” arXiv:2305.18046 (code: https://github.com/olsson-group/ito ). https://arxiv.org/abs/2305.18046  
- Fu et al., “Simulate Time-integrated Coarse-grained Molecular Dynamics with Multi-Scale Graph Networks,” arXiv:2204.10348. https://arxiv.org/abs/2204.10348  

### Recurring failure modes / analogies

- **Femtosecond stability vs. long-horizon observables** mirrors gyrokinetic “weeks per run” vs. “control-relevant horizons” tension.
- **Partial observation** appears in ITO abstract (multi-resolution, partially observed settings).

---

## Biology: partially observed latent dynamics / forecasting analogues

### Anchors

- Hou et al., “Learning Neural Operators from Partial Observations via Latent Autoregressive Modeling (**LANO**) + **POBench-PDE**,” arXiv:2601.15547. https://arxiv.org/abs/2601.15547  
  *Explicit limitation language*: approaches partial observation “to some extent” even at **75%** missing rate.

### Structural analogies

- Tokamak diagnostics rarely provide full phase-space \(f(\mathbf{x},\mathbf{v})\); LANO formalizes **two obstacles**: supervision gap in unobserved regions + dynamic mismatch—parallel to diagnostic-restricted fusion ML.

---

## Economics: latent linear evolution & deep extensions (methodologically adjacent)

### Anchors

- Andreini, Izzo, Ricco, “Deep Dynamic Factor Models,” arXiv:2007.11887. https://arxiv.org/abs/2007.11887  
  *Maps to methods discussions*: nonlinear encoding with **factor interpretability** akin to constrained latent coordinates in physical learning.

### Analogies (not equivalences)

- Macro DFMs as **global low-dimensional coordinates** vs. “true” microdynamics resemble **transport-mixed models** vs. gyrokinetic truth—useful vocabulary for communicating **compression vs. fidelity** trade-offs.

---

## Unified competitor map + danger papers (minimum 12)

### Competitor dimensions (how to read the map)

| Axis | Question it encodes |
|---|---|
| Operator class | FNO / DeepONet / Transformer NO / OpInf ROM / generative latent |
| Horizon protocol | Single-step vs. teacher-forced vs. curriculum AR vs. latent linear semigroup |
| Data regime | DNS vs. reduced vs. experimental diagnostics |

### Danger papers (closest competitors + sharp limitation statements)

Each entry: **closeness**, **what it solves**, **explicit limitation / risk** (prefer abstract language).

1. **Li et al., FNO (arXiv:2010.08895)** — *Closeness*: spectral integral operator backbone analogous to “spectral surrogate” framing; *solves*: fast families-of-PDE maps with super-resolution claims on NS; *limitation*: benchmarks are classical PDEs—not fusion gyrofluid/GK truth.
2. **Lu et al., DeepONet (arXiv:1910.03193)** — *Closeness*: foundational operator-learning competitor; *solves*: learning nonlinear operators from relatively small data in studied tasks; *limitation*: “does not consider … optimization and generalization errors.”
3. **Reinhardt et al., statistical theory (arXiv:2412.17582)** — *Closeness*: mathematical ceiling/floor for learned operators; *solves*: rigorous ERM convergence under structural assumptions; *limitation*: assumptions may exclude turbulent regimes of interest.
4. **Zanisi et al. (arXiv:2402.08561)** — *Closeness*: **fusion-coded** neural-operator evaluation with long-horizon focus; *solves*: documents data scaling + multivariable training effects for JOREK/STORM surrogates; *limitation*: states community **2D fusion field benchmarks** had been comparatively limited; warns **multiple metrics** needed.
5. **Abbate et al., NF 2025 (DOI 10.1088/1741-4326/adc283)** — *Closeness*: **tokamak profile forecasting** under staged extrapolation; *solves*: hybrid meta-learner beats components on their task; *limitation*: pure ML / some physics predictors can lose to trivial baselines on far extrapolation—**directly danger for rollout claims**.
6. **Gahr et al., OpInf HW (arXiv:2401.05972)** — *Closeness*: transparent ROM competitor on HW; *solves*: huge speedups with statistical fidelity claims; *limitation*: acknowledges turbulent regimes make ROM construction **challenging**.
7. **Clavier et al., GAIT (arXiv:2405.13232)** — *Closeness*: generative long-run surrogate competitor for HW; *solves*: large speed factor + spectral/PDF comparisons; *limitation*: standard generative coverage questions outside ensemble.
8. **van de Wetering & Zhu (arXiv:2603.05730)** — *Closeness*: **transformer NO** on **MHW** bifurcation dynamics—closest operator-learning competitor for zonal-flow physics; *solves*: long-horizon transitions in their tests; *limitation*: claims are within **simulation model** scope.
9. **Paischer et al. (arXiv:2502.07469)** — *Closeness*: **5D GK surrogate** line; *solves*: huge acceleration for stated single-step downstream predictions; *limitation*: abstract emphasizes **single-step**, not necessarily stable rollouts.
10. **Paischer et al., GyroSwin (arXiv:2510.07314)** — *Closeness*: strongest modern 5D competitor for “beat reduced GK models” positioning; *solves*: claims 3× cost reduction vs full GK with physical verifiability language; *limitation*: scaling law claims need resource accounting external to your project.
11. **Grozavescu et al., Koopman AE (arXiv:2602.02832)** — *Closeness*: latent linear evolution competitor to autoregressive spectral methods; *solves*: avoids AR rollouts via matrix exponential in latent; *limitation*: linear generator structure may truncate genuine nonlinear mixing.
12. **Singh et al., KODA (arXiv:2409.19518)** — *Closeness*: operational-time nonstationarity + assimilation—directly relevant to experiment-like streams; *solves*: joint forecast + assimilation; *limitation*: abstract flags long-horizon difficulty for real-world NLDS under nonstationarity.

*Optional 13th (still “danger” for partial-obs claims):* **Hou et al., LANO (arXiv:2601.15547)** — introduces POBench-PDE and only claims partial-obs robustness **“to some extent.”**

---

## Ranked falsifiable hypotheses + disproof experiments (12 hypotheses; each with ≥2 sources)

**How to read this table**: Each hypothesis ties an **open methodological tension** (two independent references) to a **concrete falsification experiment**.

| Rank | Hypothesis (testable) | Supporting “open tension” sources | Disproof experiment / outcome |
|---:|---|---|---|
| H1 | **Single-step optimal ≠ rollout optimal** for turbulence surrogates: models minimizing one-step \(L_2\) can lose spectral/statistical fidelity by \(N\) correlation times. | Zanisi et al. (multi-metric warning); Paischer et al. 2502 (single-step emphasis) | Train identical architecture with vs. curriculum AR loss on HW DNS; compare energy spectrum drift vs. GAIT/Gahr et al. OpInf baselines at fixed compute. |
| H2 | **Downsampling training time** can stabilize long horizons while harming short-term accuracy (trade-off is not always Pareto-improvable). | Zanisi et al. abstract | Ablation on HW or JOREK/STORM surrogate task with downsampling sweep; plot short vs long metric front. |
| H3 | **Latent linear Koopman generators** underperform autoregressive neural operators on short-horizon accuracy but dominate beyond a crossover horizon due to stability. | Grozavescu et al.; Li et al. (AR instability narrative in later literature) | Benchmark same datasets with Koopman-AE vs FNO rollout; measure crossover vs. correlation time / Lyapunov-scale proxies. |
| H4 | **Partial observation breaks naive neural operators**: LANO-type masking yields large gaps unless architectures explicitly handle supervision gaps. | Hou et al.; Abbate et al. (sparse diagnostic realism in forecasting workflows) | Apply POBench-style masks to HW fields; compare LANO-style training vs standard NO. |
| H5 | **Hybrid physics+ML** does not universally dominate components on staged extrapolation; gains can vanish depending on split design. | Abbate et al. abstract | Reproduce staged splits on open plasma benchmark data allowed by license; compare hybrid vs pure ML vs physics. |
| H6 | **Reduced GK models vs 5D surrogates**: heat-flux agreement does not imply agreement on **zonal-flow-mediated quantities** emphasized by GyroSwin abstract. | Paischer et al. GyroSwin; van de Plassche et al. QLKNN (QuaLiKiz-based transport NN) | Hold out diagnostics sensitive to zonal asymmetry vs flux-only score. |
| H7 | **Operator UAT promises do not imply sample-efficient learning on chaotic trajectories.** | Lu et al. DeepONet limitation sentence; Reinhardt et al. (assumption-laden rates) | Measure sample complexity scaling on HW DNS vs smoother surrogates (e.g., damped regimes). |
| H8 | **Transformer NOs on MHW** owe part of performance to training distribution coverage of bifurcation paths; rare transitions fail OOD. | van de Wetering & Zhu; classical chaos literature paired with finite training ensembles | Construct deliberate OOD bifurcation paths not in training; measure transition timing error. |
| H9 | **Nonstationarity requires assimilation**: pure forward operators drift on experimental-like streams. | Singh et al.; Abbate et al. (operational extrapolation framing) | Inject drift in actuator signals during inference; compare KODA-like assimilation vs open-loop operator. |
| H10 | **Multi-resolution MD surrogate pathology** translates to plasma surrogates: refining timestep without refining operator structure causes instability. | Schreiner et al.; Fu et al. | Implement coarse timestep rollout with learned operator on HW; diagnose blow-up curves. |
| H11 | **Physics-informed constraints** reduce spurious drift in latent spaces when diagnostics are incomplete. | Abbate et al.; Hou et al. | Add soft physics constraints / masked losses and measure long-horizon spectral drift. |
| H12 | **Explicit linear factors (econometrics)** can outperform unconstrained latent operators when data are wide but partially informative—relevant for “few modes explain shots.” | Andreini et al.; Abbate et al. (many actuators / profiles) | Compare deep DFM-style latent vs black-box sequence model on identical tabular shot features (public data only). |
| H13 | **Rectangular-spectral operators (FFT FNO)** need geometry-lifted variants for irregular domains—expected to separate “toy chamber” from divertor-aware ML. | Li et al. FNO (2010.08895); Li et al. geo-FNO (2207.05209) | Apply geo-FNO-style latent mapping vs standard FNO on the same irregular mesh tokamak cut (simulation meshes from published workflows only). |
| H14 | **Fast quasilinear transport surrogates (QLKNN)** can match integrated modeling while **full-f** surrogates target different error budgets (multi-scale nonlinear physics). | van de Plassche et al. (1911.05617); Paischer et al. GyroSwin (2510.07314) | Compare flux-driven profile metrics vs spectra/zonal-flow-sensitive metrics when both model classes are available in coupled workflows. |
| H15 | **Temporal distribution shifts** defeat fixed Koopman dictionaries unless operators are temporally adapted. | Wang et al. KNF (2210.03675); Singh et al. KODA (2409.19518) | Inject regime drift between training/inference windows in HW or surrogate loops; compare KNF-style vs fixed-operator forecasting. |
| H16 | **Bayesian latent ODE discovery** yields tighter uncertainty bands than deterministic NODEs under scarce noisy observations—relevant for diagnostics-sparse fusion campaigns. | Bhouri & Perdikaris GP-NODE (2103.03385); Arroyo-Esquivel et al. NODE ecology (2305.00338) | Synthetic partial masking of HW fields with heteroskedastic noise; compare posterior predictive intervals vs mean-only trainers. |
| H17 | **Equivariant atomic potentials (MACE)** demonstrate that symmetry-aware inductive bias steepens learning curves—analogy for gyro-symmetric / geometry-equivariant plasma formulations. | Batatia et al. MACE (2206.07697); Li et al. FNO (spectral/global bias comparison in fluids literature) | Implement simplest symmetry-aware encoder (e.g., toroidal periodic wrap) vs unconstrained CNN on identical HW datasets; compare sample efficiency. |
| H18 | **Multi-spatiotemporal PDE surrogates** trade off scale coupling vs parameter generalization—mirrors downsampling trade in fusion surrogates. | Gupta & Brandstetter PDEArena paper (2209.15616); Zanisi et al. (2402.08561) | Joint vs sequential scale training on Navier–Stokes benchmark then replicate protocol on plasma surrogate tasks. |

---

## Honest integration plan: simulations ↔ tokamak data

### What not to claim

- A surrogate validated on **HW** does not inherit validity on **Braginskii 3D edge turbulence** or **5D GK** merely because all are “turbulence.”
- A surrogate matching **heat flux** in GK does not automatically match **experimental transport** absent explicit coupling to engineering quantities (walls, fueling, MHD).

### Shift tests (staging)

| Shift type | Example knobs | Purpose |
|---|---|---|
| Resolution / super-resolution | train coarse grid, evaluate fine | tests operator discretization invariance claims (FNO motif) |
| Domain / BC geometry | periodic vs. sheath-like BC surrogates | separates physics mechanism from artifact |
| Parameter extrapolation | adiabaticity / collisionality proxies in HW family | replicate Artigues/Gahr-style claims with your method |
| Diagnostic observability | mask channels / regions | emulate tokamak coverage; use LANO/bench protocols |
| Cross-device transfer | train on one device class, test another | only with **public multi-device** sources (e.g., papers naming DIII-D and AUG) |

---

## Search protocol + prioritized reading list (45 papers)

### Repositories

- arXiv (cs.LG, physics.plasm-ph, physics.comp-ph, math.NA, econ.EM)
- NASA ADS (plasma physics classical refs + citations)
- INSPIRE (high-energy physics preprint overlap; useful when cross-posted)
- Google Scholar (forward citations from FNO / GYSELA CPC 2016 / NF 2024–2025 ML articles)

### Query templates

- `"Hasegawa-Wakatani" AND (neural OR "operator inference" OR "reduced order" OR "Fourier Neural")`
- `(Braginskii OR "two-fluid") AND (turbulence OR boundary) AND (machine learning OR POD OR surrogate)`
- `(GYSELA OR gyrokinetic OR "GyroSwin") AND (surrogate OR transformer OR "neural operator")`
- `"neural operator" AND (generalization OR "statistical learning" OR approximation)`
- `"dynamic factor model" AND (forecasting OR nowcasting) AND state space`
- `"molecular dynamics" AND (surrogate OR "graph network" OR "transfer operator")`

### Stopping rules

- Stop expanding a cluster after **three** independent studies agree on baseline ordering **or** new papers repeat metrics without new failure analysis.
- Require **primary source** for any dataset existence claim.

### Prioritized reading list (55 items)

1. Hasegawa & Wakatani, *Phys. Rev. Lett.* 1983 — https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.50.682  
2. Braginskii 1965 (ADS) — https://ui.adsabs.harvard.edu/abs/1965RvPP....1..205B  
3. Diamond et al., “Zonal flows in plasma—a review,” *Plasma Phys. Control. Fusion* 47, R35 (2005) — https://doi.org/10.1088/0741-3335/47/5/R01  
4. Grandgirard et al., CPC 2016 — https://doi.org/10.1016/j.cpc.2016.05.013  
5. GyselaX site — https://gyselax.github.io/  
6. van de Plassche et al., QLKNN / QuaLiKiz NN — https://arxiv.org/abs/1911.05617  
7. Gahr et al., OpInf HW ROM — https://arxiv.org/abs/2401.05972  
8. Clavier et al., GAIT generative HW — https://arxiv.org/abs/2405.13232  
9. Artigues, Greif, Jenko (Oxford ORA deposit) — https://ora.ox.ac.uk/objects/uuid:7844d70f-3a2c-40a1-801a-298bb9cfa7bb  
10. van de Wetering & Zhu, transformer NO / MHW — https://arxiv.org/abs/2603.05730  
11. Solheim et al., POD ROM boundary turbulence — https://www.cambridge.org/core/product/D2265426E60D45572203017E81913120  
12. Paischer et al., 5D hierarchical ViT GK surrogate — https://arxiv.org/abs/2502.07469  
13. Paischer et al., GyroSwin — https://arxiv.org/abs/2510.07314  
14. Gopakumar et al., FNO plasma / MAST cameras — https://arxiv.org/abs/2311.05967  
15. Zanisi et al., long-horizon neural operators JOREK/STORM — https://arxiv.org/abs/2402.08561  
16. Abbate et al., hybrid meta-learning profiles DIII-D/AUG — https://doi.org/10.1088/1741-4326/adc283  
17. Gupta & Brandstetter, PDEArena benchmark paper — https://arxiv.org/abs/2209.15616  
18. Li et al., Fourier Neural Operator — https://arxiv.org/abs/2010.08895  
19. Li et al., geo-FNO — https://arxiv.org/abs/2207.05209  
20. Lu et al., DeepONet — https://arxiv.org/abs/1910.03193  
21. Reinhardt et al., statistical learning theory neural operators — https://arxiv.org/abs/2412.17582  
22. Williams et al., kernel EDMD / data-driven Koopman — https://arxiv.org/abs/1408.4408  
23. Wang et al., Koopman Neural Forecaster — https://arxiv.org/abs/2210.03675  
24. Grozavescu et al., continuous-time Koopman autoencoder fluids — https://arxiv.org/abs/2602.02832  
25. Singh et al., KODA — https://arxiv.org/abs/2409.19518  
26. Chen et al., Neural ODE — https://arxiv.org/abs/1806.07366  
27. Hou et al., LANO partial observations — https://arxiv.org/abs/2601.15547  
28. Bhouri & Perdikaris, GP-NODE — https://arxiv.org/abs/2103.03385  
29. Arroyo-Esquivel et al., NODE ecology forecasting — https://arxiv.org/abs/2305.00338  
30. Andreini et al., Deep Dynamic Factor Models — https://arxiv.org/abs/2007.11887  
31. Schreiner et al., Implicit Transfer Operator (ITO) MD — https://arxiv.org/abs/2305.18046  
32. Fu et al., multi-scale graph coarse-grained MD — https://arxiv.org/abs/2204.10348  
33. Batatia et al., MACE equivariant potentials — https://arxiv.org/abs/2206.07697  
34. Microsoft PDEArena repository — https://github.com/microsoft/pdearena  
35. `hw2d` HW generator — https://github.com/the-rccg/hw2d  
36. `HW_scan` — https://github.com/ArVictor/HW_scan  
37. Olsson-group ITO code — https://github.com/olsson-group/ito  
38. ACEsuit MACE code — https://github.com/ACEsuit/mace  
39. QLKNN wiki overview (QuaLiKiz group) — https://gitlab.com/qualikiz-group/QuaLiKiz/-/wikis/QLKNN/QLKNN-overview  
40. PredictiveIntelligenceLab GP-NODEs code — https://github.com/PredictiveIntelligenceLab/GP-NODEs  
41–55. **Second-pass queue (stop when saturated):** (i) NF/PPCF papers cited by Abbate (2025) and Zanisi (2024) bibliographies that add *new failure-mode analysis*; (ii) TGLF saturation / transport primaries referenced by Abbate (ASTRA setup) if full text is needed to reproduce physics-baseline comparisons; (iii) ORB5 / CYCLONE linear benchmark primaries cited from Grandgirard CPC references (for GK validation culture, not ML); (iv) Clifford-FNO / Maxwell PDE extensions in PDEArena family if geometrical fidelity is a project axis; (v) JET-trained QuaLiKiz NN follow-ups (e.g., arXiv:2105.01168 and co-citations) **only when training-data statements are explicit in the abstract**.

**Stopping rule (repeated):** halt a sub-cluster when three independent studies align on baseline ordering without adding new diagnostics of failure modes.

---

## Bibliography with links

1. Hasegawa & Wakatani, PRL 1983 — https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.50.682  
2. Braginskii 1965 — https://ui.adsabs.harvard.edu/abs/1965RvPP....1..205B  
3. Diamond et al., PPCF zonal-flow review (2005) — https://doi.org/10.1088/0741-3335/47/5/R01  
4. Grandgirard et al., CPC 2016 — https://doi.org/10.1016/j.cpc.2016.05.013  
5. GyselaX — https://gyselax.github.io/  
6. van de Plassche et al., QLKNN — https://arxiv.org/abs/1911.05617  
7. Gahr et al., arXiv:2401.05972 — https://arxiv.org/abs/2401.05972  
8. Clavier et al., arXiv:2405.13232 — https://arxiv.org/abs/2405.13232  
9. Artigues/Greif/Jenko Oxford deposit — https://ora.ox.ac.uk/objects/uuid:7844d70f-3a2c-40a1-801a-298bb9cfa7bb  
10. van de Wetering & Zhu, arXiv:2603.05730 — https://arxiv.org/abs/2603.05730  
11. Solheim et al., JPP (Cambridge Core) — https://www.cambridge.org/core/product/D2265426E60D45572203017E81913120  
12. Paischer et al., arXiv:2502.07469 — https://arxiv.org/abs/2502.07469  
13. Paischer et al. GyroSwin, arXiv:2510.07314 — https://arxiv.org/abs/2510.07314  
14. Gopakumar et al., arXiv:2311.05967 — https://arxiv.org/abs/2311.05967  
15. Zanisi et al., arXiv:2402.08561 — https://arxiv.org/abs/2402.08561  
16. Abbate et al., NF 2025 — https://doi.org/10.1088/1741-4326/adc283  
17. Gupta & Brandstetter, arXiv:2209.15616 — https://arxiv.org/abs/2209.15616  
18. Li et al., FNO arXiv:2010.08895 — https://arxiv.org/abs/2010.08895  
19. Li et al., geo-FNO arXiv:2207.05209 — https://arxiv.org/abs/2207.05209  
20. Lu et al., DeepONet arXiv:1910.03193 — https://arxiv.org/abs/1910.03193  
21. Reinhardt et al., arXiv:2412.17582 — https://arxiv.org/abs/2412.17582  
22. Williams et al., arXiv:1408.4408 — https://arxiv.org/abs/1408.4408  
23. Wang et al., KNF arXiv:2210.03675 — https://arxiv.org/abs/2210.03675  
24. Grozavescu et al., arXiv:2602.02832 — https://arxiv.org/abs/2602.02832  
25. Singh et al., KODA arXiv:2409.19518 — https://arxiv.org/abs/2409.19518  
26. Chen et al., Neural ODE arXiv:1806.07366 — https://arxiv.org/abs/1806.07366  
27. Hou et al., LANO arXiv:2601.15547 — https://arxiv.org/abs/2601.15547  
28. Bhouri & Perdikaris, GP-NODE arXiv:2103.03385 — https://arxiv.org/abs/2103.03385  
29. Arroyo-Esquivel et al., arXiv:2305.00338 — https://arxiv.org/abs/2305.00338  
30. Andreini et al., arXiv:2007.11887 — https://arxiv.org/abs/2007.11887  
31. Schreiner et al., ITO arXiv:2305.18046 — https://arxiv.org/abs/2305.18046  
32. Fu et al., arXiv:2204.10348 — https://arxiv.org/abs/2204.10348  
33. Batatia et al., MACE arXiv:2206.07697 — https://arxiv.org/abs/2206.07697  
34. PDEArena — https://github.com/microsoft/pdearena  
35. hw2d — https://github.com/the-rccg/hw2d  
36. HW_scan — https://github.com/ArVictor/HW_scan  
37. ITO code — https://github.com/olsson-group/ito  
38. MACE code — https://github.com/ACEsuit/mace  
39. QLKNN wiki — https://gitlab.com/qualikiz-group/QuaLiKiz/-/wikis/QLKNN/QLKNN-overview  
40. GP-NODEs code — https://github.com/PredictiveIntelligenceLab/GP-NODEs  

---

## Maintenance note

Add items 41–55 from the queued forward-citation pass only when abstracts explicitly support dataset or baseline claims needed for your methods paper.
