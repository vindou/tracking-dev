# Beckmann transport for the pose stage: experiment

Branch `experiment/riemannian-beckmann-transport`. Question: can the pose stage of the learned proposals
(`flow/propose.py`, stage 2) run with one network evaluation per hypothesis instead of two, by learning either a
time-independent flow or its terminal map directly, as in Lee et al., *Beckmann Transport Models: From Autonomous
Flows to One-Step Maps* (arXiv 2608.01692v4)? Nothing here changes the deployed configuration; the frozen model, the
verifier, the refinement and the tracker are used as they are.

Status (2026-12-06): mathematics in section 1, results in section 2. Outcome: negative. The directly trained
terminal map is clearly worse than supervised regression of the same network; no one-step model of this line matches
the deployed two-step stage through the tracker. Nothing was deployed. The MeanFlow line is in `flow/RMF.md`.

## 1. Mathematics

### 1.1 Manifold, coordinates, metric

A pose is z = (R, p) in M = SO(3) x R^3: R the rotation of the object in the rig frame (stored as a unit quaternion
q = (w, x, y, z)), p the position of the model centroid relative to the seed of the point set, in metres.

- **Tangent vectors** are written in the body frame: xi = (w, u) in R^6 means R' = R hat(w), p' = L R u, with
  L = `POS_SCALE` = 0.1 m. w is in rad, u has no unit. This is the output convention of `model.FlowNet`.
- **Metric**: g_z(xi, xi') = w . w' + u . u', that is w . w' + p' . p'' / L^2 with translations in metres. 1 rad of
  rotation weighs as much as 100 mm of translation. It is the metric of the existing flow-matching loss.
- **Exponential and logarithm** are those of the product manifold:
  Exp_z(xi) = (R exp(hat(w)), p + L R u), Log_z(z1) = (log(R^T R1), R^T (p1 - p) / L).
  The rotation turns about a body axis while the position moves on a straight line whose direction is fixed by R at
  the base point. This is not the exponential of the group SE(3), which couples the two into a screw motion; the
  existing solver (`model._step`) uses the product form too. d_g(z, z1) = |Log_z(z1)|.
- **Embedding**: E(R, p) = (vec(R) / sqrt(2), p / L) in R^12. It is an isometric embedding (|dE[xi]|^2 = g(xi, xi)),
  does not see the sign of q, and |E(z) - E(z1)|^2 = 4 sin^2(theta / 2) + |p - p1|^2 / L^2 with theta the rotation
  angle, which is d_g^2 up to fourth order in theta.

### 1.2 Interpolant and its direction

For a source pose z0 and a data pose z1, I_s = Exp_z0(a(s) Log_z0(z1)), s in [0, 1], with a(0) = 0, a(1) = 1: the
source is at s = 0 and the data at s = 1. Its velocity in the body frame at I_s is

    dI_s/ds = a'(s) (eta, R_s^T (p1 - p0) / L),     eta = log(R0^T R1).

`model.fm_pair` runs the other way (data at t = 0, source at t = 1) and returns the velocity towards the source. For
a(s) = s the point is the same at t = 1 - s and the velocity here is minus that target (`tests_btm`:
`test_interpolant_runs_from_the_source_to_the_data`).

Schedules (`btm.schedule`), in the paper's notation alpha_s = 1 - a(s):

| name | a(s) | velocity at s = 1 | paper |
|---|---|---|---|
| `linear` | s | not zero | gamma = 0: the drift keeps size ~ 1 at the target and has no continuous value there |
| `quad` | 1 - (1 - s)^2 | zero | gamma = 1: drift ~ distance^(1/2), self-stopping |
| `piecewise:c` | linear to s = c, quadratic after | zero | equation 72 |

The velocity target is always the derivative of the interpolant that is used. Multiplying the velocity of the linear
interpolant by a weight c_s (the original Equilibrium Matching loss) is what the paper shows to give wrong endpoint
weights; it is not implemented.

log picks the rotation of angle at most pi. At exactly pi the geodesic is not unique (cut locus of SO(3)); this has
probability zero under every source used here.

### 1.3 Autonomous flow matching

b_theta(z | C) in T_z M with no time input, trained with

    L_AFM = E | b_theta(I_s | C) - dI_s/ds |_g^2,     s ~ U[0, 1].

The minimiser is b = E[dI_s/ds | I_s = z, C], which is j / nu with the current j = integral of rho_s v_s ds and the
occupation density nu = integral of rho_s ds. The same computation as in the paper (test the current against the
differential of a smooth function and integrate ds along each path) gives, on a manifold as in R^d,
div_g (nu b) = mu_0 - mu_1: the endpoints of the paths alone fix the divergence. What the paper proves from there, in
R^d, for straight paths, a smooth positive source and a target of codimension at least 2, is that the flow
dX/dtau = b(X) ends on the target and that its end map T pushes mu_0 to mu_1. That proof is not carried to the
manifold here (section 5).

Implementation: the network of `flow/model.py` with its time input held at a constant (`--t-const`, 1.0), so the
architecture, the export and the engines are unchanged. Inference: Euler steps X <- Exp_X(h b(X)) (`btm.iterate`).
The flow runs on its own clock tau; nothing says it arrives at tau = 1.

### 1.4 Terminal map and its equation

T(z | C) = the limit of X_tau started at z (frozen after arrival). T is constant along the flow, so where it is
differentiable dT_z[b(z)] = 0, with T(z1) = z1 on the target. As the paper says, the equation with pointwise boundary
values does not determine T; T is selected as the end of the flow.

### 1.5 The map as a network

The same six outputs are read as a finite displacement: T_theta(z) = Exp_z(f_theta(z)), i.e.

    T_theta(R, p) = (R exp(hat(w_theta)), p + L R u_theta).

Outputs are poses by construction, the body-frame features are reused, and the zero last layer makes T the identity
at the start. One application has the formula and the cost of one Euler step of size 1; the graph that is exported
is the graph of a one-step pose stage. The difference is what f is trained to be: for a field, the velocity at the
start of the path (the average of velocities of all paths through that point); for the map, the displacement to
where the point should end.

### 1.6 Direct training of the map

The paper's objective (equation 21, Algorithm 2), written on the manifold:

    L_BTM = E d_g^2( T(I_s), sg[ Exp_{T(I_s)}( eta dT[dI_s/ds] ) ] ) + lambda E d_g^2( T(z1), z1 ),

and in the embedding, with F = E o T:

    L_emb = E | F(I_s) - sg[ F(I_s) + eta dF[dI_s/ds] ] |^2 + lambda E | F(z1) - E(z1) |^2.

- The directional derivative dF[xi] is the derivative at e = 0 of F(q qexp(e w), p + e L R u), computed by forward-mode
  automatic differentiation (`torch.func.jvp`, `btm.map_jvp`) through everything that depends on the pose: body-frame
  points, table lookup, the 19 features, both pooling stages, the head, Exp and E. It agrees with central differences
  to 2e-5 relative (`test_directional_derivative_against_finite_differences`); a central-difference mode (`--jvp fd`)
  is there as a fallback and gives the same update.
- The whole target is detached. The gradient of the transport term is -2 eta < dF[dI_s/ds], dF/dtheta >: the value of
  the map at I_s is pulled towards its value slightly further along the path. This is not the gradient of the squared
  residual |dF[dI_s/ds]|^2, and the test checks that the two differ (`test_stop_gradient`).
- **The two forms are the same objective.** The gradient of d_g^2(x, c) in x is -2 Log_x(c), and
  Log_T(Exp_T(eta v)) = eta v, so the intrinsic transport term has exactly the value and the gradient of the embedded
  one (`test_intrinsic_form_gives_the_same_update`, to 1e-8). Only the boundary term differs (chord against geodesic
  distance, fourth order). `--form intrinsic` exists as a check.
- The value of the transport term, eta^2 |dF[dI_s/ds]|^2, measures how far the map is from being constant along the
  paths. It is large for the identity and zero for any constant map, so it says nothing by itself about whether the
  map is right.
- **What is and is not shown.** The paper's Theorem 3 says that in R^d the update vanishes at the true map. Given the
  conservation law dT[b] = 0 the same two lines hold here (the expected transport gradient is
  -2 eta integral of nu < dT[b], H >). That the conservation law holds for an end map of the Riemannian flow that
  pushes mu_0 to mu_1 is the part not proved. And as in the paper, a vanishing update at the true map says nothing
  about convergence or about other fixed points.

### 1.7 The target is one pose

For a condition C that determines the pose, mu_1(. | C) is a point mass at z_gt: codimension 6, so the singular-target
assumption holds, and the primary runs use the exact true pose as z1 (not the pose with the 0.05 rad / 4 mm noise of
`flow.train`, which is a full-dimensional target; `--target-noise` is the ablation).

But then the answer is known in closed form. Every path ends at z_gt, the drift at z points along the geodesic to
z_gt (b = Log_z(z_gt) times a positive factor), every flow line is that geodesic, and **the terminal map is the
constant map T(z | C) = z_gt**. Supervised regression of the same network towards z_gt has the same optimum, with a
direct target instead of one passed back along the paths from the boundary. Under this assumption the map objective
cannot have a better optimum than regression; it can only differ in how the optimisation goes, and where C does not
determine the pose (symmetric views, heavy occlusion): there regression is pulled to the mean of the possible poses,
while a transport map may send different starts to different poses. Regression at the same inputs is therefore the
baseline that decides whether the transport objective earns anything, and the synthetic problem of section 3 is
where the two are expected to differ.

One more link: the paper's "noisy boundary anchor" (appendix J.2, | T(I_s) - x1 |^2 for s > 0.8), extended to all s,
is exactly the regression loss. `--anchor` therefore moves the objective continuously from the paper's to regression.

## 2. Results

Trainings of 30,000 steps on the GPU machines; evaluation as described in `flow/RMF.md` section 6 (same scenes,
same metrics, truth for scoring only). Result files are on the machines under `flow/runs/btm_eval/`, not in git.

### 2.1 Commands

    python -m flow.tests_btm                                   # 16 tests: geometry, derivative, losses, interface
    python -m flow.btm_toy [--atoms 5|1]                       # synthetic problem
    python -m flow.train_btm {afm,btm,reg} --run flow/runs/NAME [--schedule quad] [--init fm]
    python -m flow.evaluate_btm controlled NAME=flow/runs/NAME/model.pt:STEPS[:H] ...
    python -m flow.propose --eval flow/data/eval_X --pose-run flow/runs/NAME/model.pt --solver-steps N [--pose-h H]
    python -m flow.evaluate_btm pipeline --ref REF_FOLDER FOLDERS...       # after the tracker judge

### 2.2 Synthetic problem (atoms with known weights on SO(3) x R^3)

| run | share error | distance to the nearest atom |
|---|---|---|
| autonomous flow, linear, 6 time units | 0.0023 | 0.034 |
| map, linear interpolant | 0.003 | 0.312 after one application, 0.083 after two, 0.050 after three |
| map, quadratic interpolant | 0.332 | 0.064 after three |
| regression | 0.176 (shares wrong) | |

With one atom the map with the linear interpolant diverged (about step 4,500); with the quadratic one it reached
0.180 / 0.027 after one / two applications, regression 0.043 after one, the autonomous flow 0.016.

- With several atoms the map allocates the mass correctly, which regression cannot, but one application does not
  land on the atoms.
- With one target, the case of section 1.7 and of perception, regression is better and the map can be unstable.

### 2.3 Perception, controlled (local / deploy share within 10 deg, 10 mm after refinement)

| model | applications or steps | local | deploy |
|---|---|---|---|
| deployed flow matching | 1 / 2 / 4 / 8 | 0.557 / 0.756 / 0.820 / 0.838 | 0.107 / 0.165 / 0.195 / 0.208 |
| distilled one-step model | 1 | 0.602 | 0.117 |
| regression | 1 / 2 / 3 | 0.586 / 0.807 / 0.859 | 0.113 / 0.204 / 0.249 |
| regression from the deployed weights | 1 / 2 | 0.657 / 0.862 | 0.136 / 0.248 |
| map, linear | 1 / 2 / 3 | 0.221 / 0.357 / 0.404 | |
| map, quadratic | 1 / 2 / 3 | 0.195 / 0.302 / 0.345 | |
| map from the deployed weights | 1 / 2 | 0.418 / 0.652 | 0.079 / 0.151 |
| autonomous flow, linear, step 1 / 0.5 / 0.25 / 0.25 | 1 / 2 / 4 / 8 | 0.332 / 0.666 / 0.755 / 0.902 | / 0.138 / 0.174 / 0.273 |
| autonomous flow, quadratic, same steps | 1 / 2 / 4 / 8 | 0.000 / 0.755 / 0.869 / 0.908 | / 0.189 / 0.229 / 0.289 |

- The map did not diverge in perception but is far behind regression at every count; the transport term does not
  shrink in training (the derivative along the path through the piecewise features is noisy).
- Regression is the best one-step model here, as section 1.7 predicts for a target of one pose.
- The autonomous flow is not a one-step method; at 4 to 8 steps it is better than the deployed flow at the same count.

### 2.4 Through the tracker (eval2, seed 0; deployed 1407 / 35 / 158)

| pose stage | evaluations | correct / wrong / none | p (correct) |
|---|---|---|---|
| deployed model, one step | 1 | 1364 / 30 / 206 | < 0.001 |
| distilled one-step model | 1 | 1375 / 30 / 195 | |
| regression | 1 | 1366 / 35 / 199 | |
| regression from the deployed weights | 1 | 1384 / 30 / 186 | 0.002 |
| regression | 2 | 1401 / 41 / 158 | |
| regression from the deployed weights | 2 | 1397 / 41 / 162 | |
| autonomous flow, linear | 2 | 1400 / 36 / 164 | |
| autonomous flow, quadratic | 2 | 1392 / 40 / 168 | 0.04 |

The map itself was not sent through the tracker: it is behind regression in every controlled figure.

### 2.5 Limits and what was not done

- One trained model per recipe and one proposal seed for this line; eval3 not run for it.
- Source mix and noisy target for the map and for regression: not run, except regression with the source mix in the
  controlled evaluation (`flow/RMF.md` 6.6).
- No claim of exact transport on the manifold and none of novelty; section 1 states what is and is not shown.
- No Jetson timing, no figures.
