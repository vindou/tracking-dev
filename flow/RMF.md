# Riemannian MeanFlow for the pose stage: second line of the one-step experiment

Branch `experiment/riemannian-beckmann-transport`, next to the Beckmann-transport line (`flow/BTM.md`). Same question:
can the pose stage of `flow/propose.py` run with one network evaluation per hypothesis instead of two? Here with the
method of Zhong et al., *Riemannian MeanFlow for One-Step Generation on Manifolds* (arXiv 2603.10718v3, ICML 2026),
read in full including the appendices. Nothing here changes the deployed configuration.

Status (2026-12-03): implemented and unit-tested; synthetic problem running; perception trainings queued behind the
BTM runs on the one shared GPU. Section 7 lists what has run and what has not. Results go into section 6.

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

None yet.

## 7. Executed and not

- Executed: implementation (`flow/rmf.py`, kind `rmf` in `flow/train_btm.py`, solver through `--pose-run`), nine unit
  tests (`flow/tests_rmf.py`), all passing together with the 24 earlier ones.
- Running: synthetic problem.
- Not yet: every perception training and evaluation of section 5; Jetson timing (the one-step graph is that of the
  existing one-step pose stage, whose engines are already timed in `flow/README.md`).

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
