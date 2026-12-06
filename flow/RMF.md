# Riemannian MeanFlow for the pose stage: second line of the one-step experiment

Branch `experiment/riemannian-beckmann-transport`, next to the Beckmann-transport line (`flow/BTM.md`). Same question:
can the pose stage of `flow/propose.py` run with one network evaluation per hypothesis instead of two? Here with the
method of Zhong et al., *Riemannian MeanFlow for One-Step Generation on Manifolds* (arXiv 2603.10718v3, ICML 2026),
read in full including the appendices. Nothing here changes the deployed configuration.

Status (2026-12-06): implemented, unit-tested, trained and evaluated through the tracker. Result (section 6): no
one-step MeanFlow model matches the deployed two-step stage (best: 14 correct poses of 1,600 behind per seed on eval2,
7 on the fresh eval3); at two steps MeanFlow ties it on eval2 and is about 10 ahead on eval3 with 7 more wrong poses.
The controls of 6.6 attribute what gain there is to the training source, not to the MeanFlow objective. Nothing here
was deployed. Section 7 lists what has run and what has not.

## 1. What the paper does

- Flow matching learns the velocity v(x, t) of a time-dependent flow and integrates it. MeanFlow learns instead the
  average velocity u(x_t, r, t) over an interval, so that one evaluation covers the whole interval.
- On a manifold, velocities at different points of a flow line live in different tangent spaces. The paper defines the
  average by parallel transport along the line to the tangent space of the current point (its equation 5) and shows
  u = v - (t - r) D_t u, with D_t the covariant derivative along the line (Proposition 3.1).
- Training: u_theta is regressed on sg[v + (interval) x derivative of u_theta along the path], the derivative by one
  Jacobian-vector product along (path velocity, time). The square is split into a flow-matching term L1 and a
  correction term L2 (equation 12); when their gradients conflict, each is projected off the other (PCGrad; the
  variant "RMF-MT").
- In practice the covariant derivative is replaced by the plain derivative of the components (equation 10);
  appendix B bounds what that loses, in normal coordinates centred at the current point.
- Evidence: sphere, torus, synthetic SO(3) densities, SE(3) grasps (success 65 % at one step against 3 % for flow
  matching and 60 % for Generalised Flow Maps), DNA promoters. RMF-MT helps on SO(3) and hurts on the SE(3) task. No
  object-pose estimation from observations.

## 2. Carried to this module

Notation of `flow/BTM.md` section 1: pose z = (R, p) in SO(3) x R^3, body-frame tangent xi = (w, u), metric
w . w' + u . u', product Exp and Log, interpolant I_s from the source (s = 0) to the data (s = 1) with velocity xi.

- **Average velocity.** U(z, s, d) in T_z M: the parallel-transported average of the flow velocity over [s, s + d]
  along the flow line through z at time s. One step: z <- Exp_z(d U(z, s, d)). The base point is the earlier time
  (the sampler starts there), so the identity reads U = v + d D_s U with the end time s + d held fixed.
- **Connection term, exact.** In body-frame components

      D_s U = d/ds (components of U) + ( w x a / 2,  w x b ),      U = (a, b), path velocity (w, .)

  The first part is the Levi-Civita connection of the bi-invariant metric of SO(3) in a left-invariant frame. The
  second is there because the body frame of the translation turns with the rotation (a constant translation in the
  rig frame has changing body components). `tests_rmf` checks this against the definition on the embedded manifold
  (tangential part of the derivative of the embedded vector) to 1e-8.
- **Why not the paper's practical rule.** Its bound assumes coordinates in which the connection coefficients vanish
  at the current point. The network here writes its output in the body frame, where they do not: for the flow to a
  single pose, where U = v exactly, the rule without the term leaves a residual and the rule with it leaves none
  (`test_identity_holds_for_the_flow_to_one_pose`). `--cov none` keeps the paper's rule as an ablation.
- **Two time modes.**
  - `--times end`: every interval ends at the data, d = 1 - s. One time input is enough, so the network, its size,
    the export graph and the engines are those of the deployed pose stage. One step is one evaluation at the network
    time 1 followed by Exp: the graph of a one-step pose stage and of the BTM map. There are no samples "without
    length"; the flow-matching value is reached only in the limit s -> 1.
  - `--times pair`: any interval, as in the paper, with 25 % of intervals without length (plain flow matching) and
    25 % ending at the data. The network gets d through a second branch of the time embedding (`rmf.PairNet`, 6,400
    weights, 0.5 %, ending in zeros so that the start is the one-time network). This is a small change of the
    architecture; at inference s and d are constants, so the branch folds into a bias.
- **Start from the deployed model.** With `--init fm` (last layer negated) U(z, s, d) starts as the velocity of the
  deployed flow towards the data at time s, which is the correct value at d = 0 for every s. MeanFlow is the one-step
  version of the same time-dependent flow, source and interpolant that are deployed; BTM replaces that flow by an
  autonomous one. This start is therefore the primary one here; zero start is the ablation.

## 3. Two points the paper does not settle

1. **The parallel-transported average is not the flow map on a curved manifold.** Exp_z(d U) is the end of the flow
   line only when the line is a geodesic (or the manifold flat). On SO(3) x R^3 the translation part is exact and
   the rotation part is off whenever the angular velocity changes direction along the line. The paper does not
   discuss this; the concurrent work of Woo et al. (arXiv 2602.07744) and Generalised Flow Maps (arXiv 2510.21608)
   define the average velocity as Log of the flow map instead.
   Implemented as `--rmf-form map`: Exp_z(d U(z, s, d)) must not change along a flow line while the end time is
   fixed, | F - sg[F + dF/ds] |^2 / d in the embedding. In flat space it has exactly the gradient of the paper's
   form (`test_map_form_in_flat_space`); with rotation it is another objective, whose solution is the flow map.
2. **Link to the BTM line.** That condition is the transport equation of `flow/BTM.md` section 1.4 for a map that
   knows the time: d/ds F(I_s, s) = 0 instead of dF[I_s'] = 0. Two differences follow from the time input alone:
   the boundary value is built in (d = 0 gives the identity; no boundary term, no weight lambda, and a constant map
   is not a solution candidate), and the one-step evaluation at s = 0 is trained on source samples only, while the
   autonomous map must be right at every point of every path with one set of weights.

Nothing is claimed beyond this: no proof that the trained one-step map transports the source to the target on the
manifold, and the paper gives none either (its guarantees are the identity and the PCGrad corollary).

## 4. What can and cannot differ from BTM and from regression

`flow/BTM.md` section 1.7 applies unchanged. When the scene determines the pose, the flow lines are the geodesics to
the true pose, the velocity is parallel along them, so U = v and d U(z, s, 1 - s) = Log_z(z_gt): the optimum of both
MeanFlow forms, of the BTM map and of supervised regression is the same constant map. The lines can differ only

- in how training gets there: a target bootstrapped backwards in time from the flow-matching velocity (MeanFlow),
  bootstrapped along the paths from the boundary (BTM), or direct (regression);
- in what the network is told: MeanFlow knows s, so at s = 0 it knows its input is a raw start;
- in scenes that do not determine the pose, where regression is pulled to a mean pose.

So the regression baseline (`btm_reg`) decides here too, and the synthetic problem is where a difference is
expected by construction.

## 5. Experiments

Shared with BTM: data, sources, held-out scenes, controlled evaluation (`flow.evaluate_btm controlled`), pipeline
through the tracker on the 1,600-scene suites with fixed verifier threshold and three refinement steps, paired tests,
truth used only for scoring. Hypotheses:

- H1 (synthetic, several atoms): one step of MeanFlow ends on the atoms with the right shares. For reference the BTM
  map got the shares (error 0.003) but one application ended 0.31 from the atoms on average (three: 0.05).
- H2 (perception): from the deployed weights, MeanFlow reaches the one-step quality of regression or better in fewer
  steps of training, because it starts at the correct d = 0 value.
- H3 (pipeline): one evaluation per hypothesis keeps the tracker result within the seed noise of the deployed two
  (about 25 correct poses of 1,600). Measured on eval2, seed 0, this does not hold for any one-step model so far: the
  deployed model at one step gives 1364 and the distilled one 1375 against 1407 (`flow/README.md` has 1390 for one
  pose step; that number was not reproduced and the difference is not explained).

| run | command (after `python -m flow.train_btm rmf --run flow/runs/NAME`) | purpose |
|---|---|---|
| `rmf_end` | `--init fm` | primary: unchanged network, paper's objective, exact connection |
| `rmf_pair` | `--times pair --init fm` | the paper's two-time sampling; 1, 2, 4 steps |
| `rmf_end_zero` | (zero start) | does the start from the deployed model matter |
| `rmf_end_map` | `--init fm --rmf-form map` | condition on the step (section 3) |
| `rmf_end_none` | `--init fm --cov none` | the paper's rule without the connection term |
| `rmf_pair_pc` | `--times pair --init fm --pcgrad` | RMF-MT; gradient cosine is logged |
| later | `--source mix:0.4,0.3,0.3`, `--target-noise` | as for BTM, on the best variant only |

Evaluation of every run: `python -m flow.evaluate_btm controlled NAME=flow/runs/NAME/model.pt:1 ...:2`, then
`python -m flow.propose --eval ... --pose-run flow/runs/NAME/model.pt --solver-steps 1` and the tracker, as for BTM.
Synthetic problem: `python -m flow.rmf_toy` (reference: time-dependent flow matching integrated with 200 steps).
Tests: `python -m flow.tests_rmf`.

Order on the GPU (one job at a time, shared card): BTM map training first (queued), then `rmf_end`, `rmf_pair`, the
evaluations of both, then the ablations in the order of the table. A training with the Jacobian-vector product takes
about 2.5 hours at the current load.

## 6. Results

Numbers of 2026-12-03/04. Trainings: 30,000 steps unless stated, on linbox01/02/03 (one RTX 4090 each). The result
files are not in the repository (`flow/runs/` is ignored); they are on the machines under `flow/runs/btm_eval/`
(`controlled*.json`, `pipeline_eval2*.json`) and the training logs under `flow/runs/NAME.log`.

### 6.1 Synthetic problem (5 atoms, 10,000 steps, 20,000 samples)

Reference: the time-dependent flow integrated with 200 steps; share error 0.0023, distance to the nearest atom 0.023.

| run | share error (1 step) | distance to nearest atom at 1 / 2 / 4 steps |
|---|---|---|
| flow matching, Euler | 0.263 | 0.74 / 0.54 / 0.20 (8 steps: 0.07) |
| `end` | 0.003 | 0.309 / 0.164 / 0.140 |
| `end_none` (paper's rule, no connection term) | | 0.645 / 0.304 / 0.188 |
| `end_map` | | 0.314 / 0.167 / 0.141 |
| `pair` | 0.0019 | 0.318 / 0.168 / 0.072 |
| `pair_pc` (gradient projection; cosine of the two gradients -0.63) | | 0.352 / 0.184 / 0.074 |
| `pair_map` | | 0.319 / 0.169 / 0.070 |

- H1 holds in part: one step gets the shares (as the BTM map did) and 96 % of the samples end at the atom the
  reference flow takes them to, but they end 0.31 from it, the same figure as the BTM map (0.312).
- The connection term matters in the body frame: without it the one-step distance doubles.
- The two forms (average velocity, step) do not differ measurably; gradient projection does not help.

### 6.2 Perception, controlled evaluation

512 held-out scenes, 32 hypotheses. Share of hypotheses within 10 deg / 10 mm after three refinement steps, from
starts around the true pose ("local") and from the starts of the inference ("deploy"); "any": share of scenes with at
least one such hypothesis from the inference starts. Truth is used for scoring only.

| model | steps | local | deploy | any |
|---|---|---|---|---|
| deployed flow matching | 1 | 0.557 | 0.107 | 0.910 |
| deployed flow matching | 2 | 0.756 | 0.165 | 0.963 |
| deployed flow matching | 4 | 0.820 | 0.195 | 0.973 |
| distilled one-step model | 1 | 0.602 | 0.117 | 0.898 |
| regression from the deployed weights (`btm_reg_fm`) | 1 | 0.657 | 0.136 | 0.939 |
| `rmf_end` | 1 / 2 | 0.502 / 0.676 | 0.098 / 0.153 | 0.861 / |
| `rmf_pair` | 1 / 2 / 4 | 0.534 / 0.732 / 0.787 | 0.107 / 0.170 / 0.191 | 0.902 / 0.957 / |
| `rmf_end_zero` | 1 | 0.371 | 0.065 | |
| `rmf_end_map` | 1 | 0.500 | | |
| `rmf_end_none` | 1 | 0.394 | | |
| `rmf_pair_pc` | 1 / 2 | 0.538 / 0.740 | | |
| `rmf_pair_ad` (`--adaptive-p 1`) | 1 / 2 / 4 | 0.601 / 0.738 / 0.798 | 0.109 / 0.150 / 0.176 | 0.947 / 0.977 / |
| `rmf_end_ad` | 1 / 2 | 0.507 / 0.659 | 0.094 / | 0.920 / |
| `rmf_pair_lr`, `rmf_end_lr` (`--lr 1e-4`) | 1 / 2 | 0.559 / 0.766, 0.550 / 0.743 | 0.110 / 0.173 | |

- H2 does not hold: no MeanFlow run reaches regression from the same weights at one step (0.657).
- The start from the deployed model matters (0.502 against 0.371), and so does the connection term (0.394 without).
- Two time inputs beat one; the loss weight of the original MeanFlow is the largest single gain at one step.
- At the standard learning rate the starting weights are lost early (0.27 to 0.37 at step 5,000) and recovered slowly.
  The correction term does not shrink during training (its root mean square grows): the derivative along the path
  through the piecewise features is noisy. The same was seen for the BTM map.

### 6.3 Ablations of section 8 (controlled)

Base: `--times pair --init fm --adaptive-p 1 --lr 1e-4`. Local / deploy at 1, 2 and 4 steps.

| run | 1 step | 2 steps | 4 steps |
|---|---|---|---|
| `m_base` | 0.573 / 0.103 | 0.717 / 0.142 | 0.781 / 0.169 |
| `m_pend`, `m_req10` | 0.570, 0.569 | as base | as base |
| `m_ad05` | 0.598 / 0.116 | 0.759 / 0.165 | 0.811 / 0.191 |
| `m_anchor` | 0.588 | 0.723 | 0.783 |
| `m_noise` | 0.568 / 0.098 | 0.701 | 0.769 |
| `m_quad` | 0.528 / 0.092 | 0.678 / 0.130 | 0.773 / 0.165 |
| `m_lr3` | 0.584 / 0.105 | 0.729 / 0.145 | 0.788 / 0.170 |
| `m_end` | 0.484 / 0.084 | 0.605 / 0.113 | |
| `m_long` (90,000 steps) | 0.593 / 0.108 | 0.735 / 0.148 | 0.794 / 0.174 |
| `m_mix` | 0.549 / 0.136 | 0.754 / 0.225 | 0.828 / 0.259 |
| `m_dep` | 0.491 / 0.154 | 0.693 / 0.251 | 0.779 / 0.287 |
| `m_mix_hi` (standard learning rate) | 0.558 / 0.192 | 0.766 / 0.304 | 0.828 / 0.344 |
| `m_dep_hi` (standard learning rate) | 0.474 / 0.262 | 0.695 / 0.387 | 0.777 / 0.443 |
| `m_mix_ad` (`m_mix` with `--adaptive-p 0.5`) | 0.463 / 0.108 | 0.765 / 0.292 | 0.844 / 0.341 |
| `m_dep_ad` (`m_dep` with `--adaptive-p 0.5`) | 0.417 / 0.119 | 0.692 / 0.352 | 0.776 / 0.411 |

- The split of two steps: 0.5 is best or equal (base: 0.690 at 0.3, 0.711 at 0.7, 0.717 at 0.5).
- Sampling of the intervals, the supervised end-point term, the noisy target, the quadratic interpolant, the learning
  rate between 1e-4 and 3e-4 and three times the training length change the one-step share by 0.02 or less, or lower
  it. `m_long` is flat from step 50,000.
- Training on the starts of the inference raises the share of good hypotheses from those starts two- to threefold at
  every step count, at some cost from local starts when 70 % of the starts are of that kind.
- The weaker weight helps alone and hurts at one step together with the source mix.

### 6.4 Through the tracker (eval2, 1,600 scenes, fixed verifier threshold, three refinement steps)

Correct / wrong per seed; in brackets the paired sign test of the correct poses against the deployed stage on the
same seed. The deployed stage reproduces the earlier baseline exactly on seed 0.

| pose stage | steps | seed 0 | seed 1 | seed 2 | sum |
|---|---|---|---|---|---|
| deployed | 2 | 1407 / 35 | 1396 / 40 | 1400 / 43 | 4203 / 118 |
| `m_mix` | 2 | 1403 / 41 (0.57) | 1395 / 43 (1.0) | 1402 / 42 (0.87) | 4200 / 126 |
| `m_mix_hi` | 2 | 1406 / 39 (1.0) | 1389 / 45 (0.31) | 1405 / 41 (0.52) | 4200 / 125 |
| `m_dep` | 2 | 1408 / 36 (1.0) | 1385 / 49 (0.08) | 1406 / 39 (0.44) | 4199 / 124 |
| `rmf_pair_ad` | 1 | 1394 / 39 (0.04) | 1386 / 45 (0.15) | 1381 / 40 (0.01) | 4161 / 124 |
| `m_mix_hi` | 1 | 1386 / 41 (0.005) | 1374 / 47 (0.002) | 1376 / 43 (0.003) | 4136 / 131 |
| `m_dep` | 1 | 1382 / 38 (0.001) | 1376 / 36 (0.008) | 1367 / 38 (<0.001) | 4125 / 112 |

Seed 0 only: deployed model at one step 1364 / 30; distilled 1375 / 30; regression 1366 / 35; regression from the
deployed weights 1384 / 30 (one step), 1397 / 41 (two); `rmf_pair` 1350 / 38 (one), 1398 / 40 (two); `m_mix` one step
1382 / 32; `m_dep_hi` 1382 / 38 (one), 1407 / 46 (two; wrong poses +15 / -4, p = 0.02). With 64 hypotheses and one
step: `rmf_pair_ad` 1401 / 46 (wrong poses p = 0.035), regression from the deployed weights 1401 / 42, deployed
model 1385 / 39.

- **H3 does not hold.** The best one-step model (`rmf_pair_ad`) is 14 correct poses per seed behind the deployed
  two-step stage, significantly on two of three seeds. It is the best one-step model measured on this branch
  (deployed model at one step: 43 behind on seed 0).
- **At two steps MeanFlow ties the deployed stage** on correct poses (3 to 4 fewer of 4,800) with 6 to 8 more wrong
  ones in three seeds. That is the deployed cost, so nothing is gained.
- **The controlled share from inference starts does not predict the tracker result.** `m_mix_hi` at one step has
  more good hypotheses from those starts (0.192) than the deployed stage at two (0.165) and is 22 correct poses per
  seed behind; `m_dep_hi` has more than twice as many at two steps and the same correct poses with 11 more wrong.
- Pattern across all models: at the fixed verifier threshold, more accepted hypotheses give the same number of
  correct poses and more wrong ones. The pose stage does not look like the limit of the pipeline at two steps.
- 64 hypotheses at one step reach the correct poses of the deployed stage with more wrong ones and twice the
  refinement and verifier work (not timed).

### 6.5 Fresh suite (eval3, 1,600 scenes used for no choice), three seeds

Correct / wrong; in brackets the paired sign test of the correct poses. The deployed stage was run again on seed 0
and reproduces the earlier eval3 baseline scene by scene (1356 / 55 / 189).

| pose stage | steps | seed 0 | seed 1 | seed 2 | sum |
|---|---|---|---|---|---|
| deployed | 2 | 1356 / 55 | 1371 / 47 | 1374 / 49 | 4101 / 151 |
| `m_mix_hi` | 2 | 1378 / 58 (0.005) | 1379 / 55 (0.31) | 1373 / 59 (1.0) | 4130 / 172 |
| `rmf_pair_ad` | 1 | 1356 / 45 (1.0) | 1354 / 53 (0.04) | 1371 / 43 (0.80) | 4081 / 141 |

Seed 0 only: `m_mix` at two steps 1367 / 60 (0.11).

- `m_mix_hi` at two steps: about 10 more correct poses per seed and 7 more wrong ones. Significant on seed 0 only,
  where the deployed stage drew low. On eval2 the same model tied (6.4). Not a result to deploy on.
- `rmf_pair_ad` at one step: 7 correct poses per seed behind with 3 fewer wrong ones; closer than on eval2.

### 6.6 Controls and second training seeds (2026-12-05, controlled evaluation)

`--fm-only` sets every interval to zero length: plain flow matching through the same training code, from the same
deployed weights, with the same schedule. Local / deploy shares as in 6.2.

| run | what | 1 step | 2 steps | 4 steps |
|---|---|---|---|---|
| deployed | | 0.557 / 0.107 | 0.756 / 0.165 | 0.820 / 0.195 |
| `m_mix_hi` | MeanFlow, source mix | 0.558 / 0.192 | 0.766 / 0.304 | 0.828 / 0.344 |
| `c_fm_mix` | flow matching, source mix | 0.311 / 0.140 | 0.748 / 0.483 | 0.858 / 0.582 |
| `c_fm_ft` | flow matching, no mix | 0.615 / 0.129 | 0.807 / 0.198 | 0.865 / 0.233 |
| `c_reg_mix` | regression, source mix | 0.540 / 0.264 | 0.830 / 0.580 | |
| `m_mix_hi_s1` | `m_mix_hi`, `--seed 1` | 0.563 / 0.193 | 0.764 / 0.300 | 0.832 / 0.347 |
| `rmf_pair_ad_s1` | `rmf_pair_ad`, `--seed 1` | 0.599 / 0.110 | 0.736 / 0.150 | |
| `m_lite10` | `rmf_pair_ad` recipe, `mix:0.15,0.75,0.1` | 0.598 / 0.145 | 0.762 / 0.215 | |
| `m_lite15` | `mix:0.2,0.65,0.15` | 0.594 / 0.159 | 0.766 / 0.245 | |
| `m_pair_map` | step condition, two times | 0.601 / 0.110 | 0.739 / 0.150 | 0.797 / 0.176 |
| `m_end_mix` | one time input, source mix | 0.435 / 0.137 | 0.656 / 0.256 | |

- **The source mix, not MeanFlow, carries the gain from inference starts.** Plain flow matching with the mix has more
  good hypotheses from those starts at two steps than `m_mix_hi` (0.483 against 0.304), regression with the mix more
  still. Further plain fine-tuning without the mix already improves on the deployed model in this evaluation.
- The training seed moves the controlled numbers by 0.005 or less.
- A light source mix keeps the one-step accuracy of `rmf_pair_ad` and raises the share from inference starts.
- The step-condition form equals the paper's form in perception as in the synthetic problem; the network with one
  time input stays behind with the mix too.
- **None of this is confirmed through the tracker**, and 6.4 shows that this evaluation does not predict it. The
  tracker runs (both suites, seed 0: `c_fm_mix`, `c_fm_ft`, `c_reg_mix` at two steps, `c_reg_mix` and `m_lite15` at
  one, both second seeds) were lost to a reboot of linbox01 on 2026-12-05 and started again on 2026-12-06; folders
  `flow/data/eval_b_e{2,3}_{cfmmix2,cfmft2,cregmix2,cregmix1,mlite15_1,rmfpairadB1,mmixhiB2}_s0` there.

## 7. Executed and not

- Executed: implementation (`flow/rmf.py`, kind `rmf` in `flow/train_btm.py`, solver through `--pose-run`), nine unit
  tests (`flow/tests_rmf.py`); the synthetic problem; every training of sections 5, 8 and 6.6; controlled evaluation
  of all; the tracker on eval2 and eval3 for the models of 6.4 and 6.5, three seeds for the leading configurations.
- Started, not read (2026-12-06): the fourteen tracker runs named in 6.6.
- Not done: Jetson timing (at one step the graph is that of the existing one-step pose stage plus a folded bias);
  timing of the 64-hypothesis variant; figures (`flow/btm_plots.py` is committed untested, without its
  `flow/btm_figs/spec.json`).
- Not explained: `flow/README.md` gives 1390 for one pose step of the deployed model; measured here 1364.
- Machines: linbox01 (`~/tracking-flow`, scene suites, tracker judge, all tracker result folders), linbox02 and
  linbox03 (`~/tracking-flow` with a pip-installed venv, training data, runs). Queues: `flow/btm_queue.sh` with
  `btm_jobs*.txt`. Checkpoints and result files stay there and under the ignored `flow/runs/`; none are in git.

## 8. Ablations towards beating the deployed pose stage (started 2026-12-03)

Target: through the tracker, more correct poses than the deployed two-step stage (1407 / 35 / 158 on eval2, seed 0)
at the same or a lower number of network evaluations, without more wrong poses. Three routes:

1. One evaluation per hypothesis, 32 hypotheses (half the cost).
2. One evaluation per hypothesis, 64 hypotheses (`flow.propose --orient 64`): the network cost of the deployed
   stage, but twice the refinement and verifier work, which has to be timed.
3. Two evaluations per hypothesis, 32 hypotheses (the deployed cost).

What the first runs say: the bootstrapped target is noisy (the loss weight of the original MeanFlow helps most), the
standard learning rate loses the starting weights, the curves still rise at 30,000 steps, and the tracker result
follows the share of scenes with a good hypothesis from inference-like starts, which the training source (starts
around the true pose) does not cover.

Base of the ablations: `rmf --times pair --init fm --adaptive-p 1 --lr 1e-4`, one change at a time:

| run | change | question |
|---|---|---|
| `m_base` | none | weight and small learning rate together |
| `m_mix`, `m_dep` | `--source mix:0.4,0.3,0.3`, `mix:0.1,0.2,0.7` | train on the starts the inference uses |
| `m_anchor` | `--end-anchor 1` | supervised end-point term on intervals to the data (not MeanFlow) |
| `m_noise` | `--target-noise` | the target of the deployed model |
| `m_long` | `--steps 90000` | is it only training length |
| `m_pend`, `m_req10` | `--p-end 0.5`, `--r-eq-t 0.1` | sampling of the intervals |
| `m_ad05` | `--adaptive-p 0.5` | strength of the weight |
| `m_quad` | `--schedule quad` | the interpolant that was best for the autonomous flow |
| `m_lr3` | `--lr 3e-4` | learning rate |
| `m_end` | `--times end` | the unchanged network with the same recipe |

Each is evaluated at 1, 2 (split 0.3, 0.5, 0.7) and 4 steps in the controlled evaluation; the changes that help are
combined, and the best models go through the tracker on eval2 (three seeds) and the fresh eval3, paired against the
deployed stage.
