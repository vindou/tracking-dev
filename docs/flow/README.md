# flow: learned pose proposals for the tracker

A network trained only on synthetic depth data proposes where the object is, a second small network rejects the
proposals it does not believe, and the tracker's own ICP and fit check decide. This folder holds the one model that
is meant to be deployed, its training, its evaluation through the tracker core, and a viser demo.

Status: evaluated on synthetic scenes through the tracker core on the Mac, and live on the Jetson: an inference
process (`deploy/trk_flow`, C++ with TensorRT) feeds the tracker's hint buffer while the tracker searches, tested with
synthetic scenes played into the pair buffer (about 175 ms per depth pair). Not tested with the cameras or on real
data (see "Not done").

## Result (1,600 synthetic scenes, 320 per kind; `flow/data/eval2`)

One depth pair per scene, tracker in search state. Correct = a pose was accepted and is within 10 mm and 10 degrees
of the truth; wrong = accepted and farther; none = nothing accepted. Both columns use the same ICP and fit check
(`tracker/build-mac/trk_hint_eval`).

| scenes | classical search: correct / wrong / none | flow + verifier + ICP: correct / wrong / none |
|---|---|---|
| clean (object only) | 313 / 4 / 3 | 317 / 0 / 3 |
| hand (held from above: palm, fingers, forearm) | 237 / 16 / 67 | 263 / 3 / 54 |
| rod (object on a thin rod) | 303 / 6 / 11 | 320 / 0 / 0 |
| structures (boxes, cylinders, a plate behind) | 45 / 64 / 211 | 295 / 5 / 20 |
| everything (hand + structures + plate) | 60 / 44 / 216 | 209 / 34 / 77 |
| all | 958 / 134 / 508 | 1404 / 42 / 154 |

- These are the proposals made on the Mac (`flow/data/eval_demo`, what the demo shows). The same model run on the
  GPU machine gives 1407 / 42 / 151; the two runs differ only in their random numbers.
- 47 % more correct poses than the classical search and a third of the wrong ones. Of the accepted poses, 97 % are
  correct (classical: 88 %).
- The weak kind is heavy clutter: 34 of the 42 wrong poses.
- The classical numbers are without a background map (`trk_bgmap`), the tracker's intended defence against static
  structure; a hand or a rod cannot be mapped.
- The table is the model with its first solver (4 Runge-Kutta steps per stage). The deployed configuration uses
  Euler steps and gives the same result within the noise; see "Deployed configuration".
- If the learned path hands nothing over, the tracker continues with the classical search. Counting that: about 1420 /
  60 / 120 (the classical part varies by a few scenes between runs).
- The minimum score of the verifier (0.85) was chosen on this same set. On fresh scenes the deployed configuration
  gives 1356 / 55 / 189 against 937 / 139 / 524 for the classical search; see "Fresh scenes and robustness".

## Deployed configuration (Jetson Orin Nano, TensorRT 10.3)

Same weights as the table above; what changed is how they are run.

- **Solver.** Euler: 2 steps in the position stage, 2 in the pose stage, then 3 point-to-plane refinement steps
  instead of 6. These are the defaults of `propose.py` since 2026-11-28 (before: 4 + 2 steps and 6 refinement steps;
  the pose stage took 8 steps at first; the tables of this section up to "Current engines" are from the
  configuration with 4 + 8). The verifier is the one trained after 6 refinement steps.
- **Last pose.** In the live path, while the tracker's last accepted pose is younger than 1.5 s, its position is a
  further position of the pose stage whenever the position stage gives two or more positions and none within 30 mm
  of it; with four it replaces the weakest (`trk_flow --extra-ms`, 0 turns it off). It costs no time. Spending a
  separate first proposal on that position alone (`--prior-ms`) is off: faster when the object is still there,
  slower when it is not (live table below).
- **Activation.** The engines use the tanh form of GELU (`export.py --act tanh_gelu`), which TensorRT runs about
  30 % faster; the weights are unchanged.
- **Verifier and single positions.** The verifier is rearranged like the network (`export.FastVerifier`, same
  output). For a scene that gives one position, `trk_flow` runs engines for 32 hypotheses instead of 128.
- **Graph.** The network is rearranged for TensorRT (`export.FastNet`): the part of the 448 -> 256 layer that is the
  same for all points of a hypothesis is computed once per hypothesis, and the per-point layers are 1 x 1
  convolutions on a 16 x 32 grid with pooling layers. Same outputs as the model (below 0.01 degrees in PyTorch).
- **Precision.** float16 engines.

| run (1,600 scenes) | correct / wrong / none |
|---|---|
| Mac, PyTorch, 4 Runge-Kutta steps in both stages (the table above) | 1404 / 42 / 154 |
| Mac, PyTorch, Euler 4 + 8 | 1401 / 44 / 155 |
| Jetson, TensorRT float32, Euler 4 + 8 | 1394 / 41 / 165 |
| Jetson, TensorRT float16, Euler 4 + 8 (deployed) | 1395 / 42 / 163 |

The two Jetson runs have identical inputs and differ in 25 scenes (+13 -12 correct). The Jetson and Mac runs use
different random numbers; their differences are within the noise floor (p = 0.35 to 0.57, paired sign test).

Time per depth pair on the Jetson, networks only (median over the 1,600 scenes, including the copies between the
engines; preparing the cloud, the seeds and the point sets is not included and was not timed there):

| | position stage | pose stage, refinement, verifier | sum |
|---|---|---|---|
| float16 | 23 ms | 150 ms | 173 ms |
| float32 | 34 ms | 228 ms | 261 ms |

**Current engines** (`export/graphs.py --deploy`, `deploy/build_engines.sh`, folder `~/flow_probe/p2rf3`; MAXN_SUPER mode, GPU at
1020 MHz, where the earlier engines take 153 ms instead of 173). The 1,600 scenes through `trk_flow` on the Jetson,
float16, judged by the tracker; all runs have the same inputs:

| engines | correct / wrong / none | ms per pair, median (p90) | networks, 4 positions / 1 position |
|---|---|---|---|
| GELU, Euler 4 + 8 (`~/flow_probe/frozen`) | 1402 / 43 / 155 | 163 (179) | 159 ms / - |
| tanh-GELU, Euler 4 + 4 (`~/flow_probe/tanh`) | 1401 / 52 / 147 | 88 (104) | 84 ms / 32 ms |
| tanh-GELU, Euler 4 + 2, 6 refinement steps (`~/flow_probe/tanh2`, deployed until 2026-11-28) | 1385 / 36 / 179 | 64 (81) | 61 ms / 27 ms |
| tanh-GELU, Euler 2 + 2, 3 refinement steps (deployed) | 1394 / 42 / 164 (other seeds: 1402 / 39 / 159, 1404 / 39 / 157) | 54 (69) | 50 ms / 20 ms |
| ReLU retrain, Euler 4 + 4 (`flow/runs/flow_relu`, not adopted) | 1366 / 47 / 187 | 75 (91) | 72 ms / 29 ms |

Two pose steps against four: correct +29 -45 (p = 0.08), wrong +5 -21 (p = 0.002), 32 more scenes without a pose;
the lost correct poses are in the cluttered scenes (everything 215 -> 202, hand 256 -> 251). In PyTorch the two are
level (1399 / 42 / 159 against 1395 / 38 / 167; one step: 1390 / 37 / 173). Two steps were chosen for the time and
the live result below. Four steps against the earlier engines: correct +30 -31; wrong +17 -8 (p = 0.11). The ReLU model (same training, `train.py --act relu`) equals the frozen model in PyTorch with 6
pose steps (1399 / 43 / 158) but loses 36 correct scenes through these engines (p < 0.001); whether the 4 steps or
float16 cause that was not separated (float32 engines later gave 1373 / 42 / 185, so it is not float16). Engine
times: position stage 13.5 ms, pose stage 18.7 with 2 steps and 41.6 with 4 (one position 5.3 and 10.7), refinement
8.1 (2.6), verifier 15.9 (4.1).

The GPU clock matters as much as the engines in the live path: left to its governor the clock falls to 306 MHz
while the inference process waits, and the next proposal then takes about 148 ms of network time instead of 84
(`jetson_contention.sh`; CPU, memory and the tracker running alongside make no difference). With the lowest clock
set to 1020 MHz (docs/MACHINE_CHANGES.md; set at every boot by the systemd unit `gpu-clock-floor.service` since 2026-11-27) the 200-scene live test gives:

| engines | correct / wrong / none | scene appears -> pose published, median (p90) | capture -> hints published |
|---|---|---|---|
| Euler 4 + 4, clock left to the governor | 181 / 9 / 10 | 195 ms (245) | - |
| Euler 4 + 4, clock floor | 180 / 9 / 11 | 128 ms (161) | 134 ms |
| Euler 4 + 2, clock floor (deployed) | 182 / 8 / 10 | 97 ms (130) | 105 ms |

Solver and other runs behind these choices (PyTorch on linbox01, tracker on the Mac, paired against Euler 4 + 6 =
1396 / 44 / 160): pose stage with Euler x 8, 5, 4, 3: 1395 / 43 / 162, 1396 / 42 / 162, 1395 / 38 / 167, 1392 / 44 /
164; two-step Adams-Bashforth x 4, 3: 1396 / 44 / 160, 1398 / 42 / 160; unequal step sizes: no difference; dropping
hypotheses during the solve (racing): 36 to 77 fewer correct; scoring one of each set of agreeing hypotheses: 4 to 11
fewer correct; INT8: no gain with GELU. A second-order step from a predicted derivative of the field (`fewstep.py`, target by
Jacobian-vector product) is worse than Euler at the same number of evaluations even with the exact derivative (x 2:
10.4 deg median end error against 5.1), so no head was trained; distillation to fewer steps (also `fewstep.py`) was
not run, because two plain steps already hold. A position from the tracker's last pose instead of the position stage (true
position moved by 10 to 40 mm, 32 hypotheses): 1433 to 1437 correct and 4 to 8 wrong; not built into the live path.

The first export (model as written, 4 Runge-Kutta steps, float16) took about 415 ms. Tried and not adopted: handing
over one position at a time and stopping at the first the tracker accepts (about 60 ms typical; simulated: 1393 / 46
/ 161, but 12 more wrong poses among structures); merging hypotheses that have converged (they do not converge before
the refinement); builder optimization levels 4 and 5, CUDA graphs and mixed precision (8 % at best).

### Engine checks and speed variants (2026-11-27 and 28)

The runs behind the configuration deployed on 2026-11-28 (Euler 2 + 2, three refinement steps, last-pose prior).
Counts are correct / wrong / none of 1,600 scenes; the same configuration with other random numbers ranges over
about 25 correct poses, so three seeds were run where it matters.

Engine sets on the Jetson (`trk_flow --seed-offset 0, 1, 2`; network time for four positions):

| position + pose steps, refinement steps | correct, three seeds | seed 0 | networks |
|---|---|---|---|
| 4 + 4, 6 | 1401, 1401, 1406 | 1401 / 52 / 147 | 84 ms |
| 4 + 2, 6 (deployed until then) | 1385, 1385, 1378 | 1385 / 36 / 179 | 60.8 ms |
| 2 + 2, 3 (`~/flow_probe/p2rf3`, deployed) | 1394, 1402, 1404 | 1394 / 42 / 164 | 50.4 ms |
| 2 + 2, 6 / 1 + 2, 6 / 4 + 2, 3 | - | 1375 / 43 / 182, 1371 / 37 / 192, 1393 / 43 / 164 | 54.9 / 52.1 / 55.9 ms |
| 4 + 1, 6 with float32 refinement | - | 1384 / 37 / 179 | 51.8 ms |
| 2 + 1, 6 with float32 refinement | - | 1381 / 36 / 183 | 46.1 ms |
| 2 + 1, 3 / 1 + 1, 3 | - | 1343 / 29 / 228, 1348 / 37 / 215 | 40.8 / 38.3 ms |

- **The six-step float16 refinement engine of the earlier sets (`tanh`, `tanh2`) is inaccurate.** `trk_flow --dump` writes the inputs
  and outputs of every engine and `replay.py` runs PyTorch on them: position stage, pose stage and verifier agree
  (0.03 mm, 0.0 degrees median, 68 of 169,824 decisions changed), the refinement engine ends a median 11.6 degrees
  from PyTorch and passes 26 % fewer hypotheses. With good pose-stage output the tracker result hardly changes
  (two steps: 1389 / 41 / 170 with `--refine-tag fp32` against 1385 / 36 / 179); at four steps it gives 15 more wrong
  poses (52 against 37, and 36 for PyTorch on the same inputs); with one pose step it fails (1162 / 14 / 424 against
  1384 / 37 / 179). The three-step float16 engine and the refinement engine of the ReLU set agree with float32 (one
  scene of 1,600 differs), so it is that build, not float16 as such. Float32 refinement costs 0.9 ms.
- **Two pose steps against four**: PyTorch on the engine's own inputs loses 15 (1403 / 36 / 161 to 1388 / 41 / 171,
  +10 -25); on linbox01 with three seeds +4, -4, -10. The earlier "level" result was one favourable seed.
- **Fewer steps elsewhere hold** (PyTorch, against Euler 4 + 2 = 1399 / 42 / 159): position stage with 3, 2, 1 steps
  1407 / 40 / 153, 1402 / 37 / 161, 1393 / 42 / 165; refinement with 4, 3 steps 1396 / 44 / 160, 1398 / 40 / 162.
  One pose step needs all six refinement steps (see the table).
- **Worse**: verifier on 256 points 1376 / 41 / 183; frozen model on 256 points 1347 / 29 / 224; a model trained on
  256 points (`train.py --points 256`, verifier not retrained) 1368 / 30 / 202; a narrower second per-point stage
  (`--mid 128,256`) 1380 / 38 / 182. Distillation to one pose step (`fewstep.py distill`, 8,000 steps) 1393 / 41 /
  166, no better than one plain step (1390 / 37 / 173).
- **ReLU** instead of GELU (retrained): the engines reproduce PyTorch (1366 / 47 / 187 against 1371 / 43 / 186 on the
  same inputs), but the model is 15 to 35 correct poses worse than the frozen one on the Jetson's inputs (two seeds),
  against 0 to 6 in the PyTorch pipeline. Left out.
- **Position from a prior** (`trk_flow --prior-mm X`: no position stage, the true position moved by X mm, 32
  hypotheses, 13.2 ms of networks): 10 mm 1421 / 3 / 176, 40 mm 1391 / 6 / 203, 80 mm 1189 / 3 / 408, 150 mm 13 / 0 /
  1587. Positions of the position stage moved by 20 / 40 mm (`--center-shift-mm`): 1373 / 42 / 185, 1359 / 40 / 201.
- **Idle penalty** (`jetson_idle.sh`, clock floor on): a proposal after a pause takes 68 ms of networks against 60.5
  back to back. It appears between 50 and 100 ms of pause (10, 20, 50 ms: +0.2 to +0.7 ms; 100 to 700 ms: +7.5),
  sits in the three convolution engines (13 to 15 % each, not in the refinement) and is not removed by the CPU
  governor, the deep CPU idle state, GPU runtime power management, the memory clock, the GPU driver's power and
  clock gating or load scaling, nor by a small engine run every 30 or 60 ms of the pause (`--keepalive-ms`). Cause
  not found; a live proposal after a loss is always the slower case.

## Live path on the Jetson

`live/trk_flow` reads the newest depth pair from the capture buffer while the tracker is in search state, computes
the hypotheses and publishes up to 16 in the hint buffer `/trk_hints`; the tracker tries them in its next search
cycle if they are at most 400 ms old (docs/tracker/DESIGN.md section 13). It is the pipeline of `propose.py` in C++ with
the four engines; `live.py` is the same in Python (numpy) and was the reference for it.

The same 1,600 scenes through the whole process on the Jetson, hints judged by `trk_hint_eval` on the Mac:

| process | correct / wrong / none | ms per pair, median (p90) | of which outside the networks (median by kind) |
|---|---|---|---|
| `trt_run.py` engines, preparation in PyTorch on the Mac | 1395 / 42 / 163 | 173 (networks only) | not timed |
| `live.py` (numpy) | 1388 / 50 / 162 | 211 (314) | 24 to 116 |
| `live/trk_flow` (C++) | 1402 / 43 / 155 | 175 (191) | 2 to 15 |

The three use different random numbers; the differences are within the noise floor.

Live test (`live_test.sh`): 200 scenes (every 8th, 40 per kind), each shown for 2 s after 0.7 s of empty images, in
the pair buffer at 90 Hz, with the tracker and the inference process running together on the Jetson. First pose the
tracker accepts while the scene is shown:

| | correct / wrong / none | scene appears -> pose published, median (p90) | accepted from a hypothesis |
|---|---|---|---|
| tracker alone | 112 / 17 / 71 | 835 ms (860) | - |
| with `live.py` | 181 / 7 / 12 | 305 ms (891) | 183 |
| with `live/trk_flow` | 179 / 10 / 11 | 269 ms (310) | 186 |

With the engines Euler 4 + 2, the clock floor and the tracker build of 2026-11-27 (`live_test.sh 8 0 "hints nohints" tanh2 ...`):

| | correct / wrong / none | scene appears -> pose published, median (p90) |
|---|---|---|
| tracker alone | 112 / 17 / 71 | 838 ms (859) |
| with `trk_flow` | 182 / 8 / 10 | 96 ms (129) |
| tracker with `icp.correspondence_search=bounded hints.threads=4` | 183 / 9 / 8 | 95 ms (127); slowest cycle that tries hypotheses 22 ms against 43 |
| `trk_flow --reuse-ms 300` (the next proposal keeps the positions) | 179 / 10 / 11 | 96 ms (129) |
| every scene shown twice (`trk_scenes --again 2`), second showing | 92 / 3 / 5 of 100 | 97 ms (126) |
| the same with `trk_flow --prior-ms 1500` (first proposal from the tracker's last pose) | 91 / 4 / 5 of 100 | 39 ms (59) |

With the deployed engines (Euler 2 + 2, three refinement steps; `flow/runs/live_deploy*`):

| | correct / wrong / none | scene appears -> pose published, median (p90) |
|---|---|---|
| 200 scenes, last-pose prior on (default) | 181 / 8 / 11 | 96 ms (139) |
| every scene shown twice, prior on: first / second showing | 90 / 6 / 4, 91 / 4 / 5 | 103 ms (142) / 39 ms (53) |
| every scene shown twice, `--prior-ms 0`: first / second showing | 88 / 7 / 5, 91 / 4 / 5 | 84 ms (116) / 84 ms (110) |

| every scene shown twice, last position as a further position (`--extra-ms`, the default now): first / second showing | 90 / 6 / 4, 91 / 4 / 5 | 84 ms (122) / 84 ms (110) |
| 200 scenes, the same | 179 / 9 / 12 | 84 ms (112) |

The rows with "prior on" are `--prior-ms 1500`, a separate first proposal on the last position alone. It costs about 19 ms when the object reappears somewhere else (the first proposal is spent on the old position:
16 of 184 such proposals gave a hypothesis) and saves about 45 ms when it reappears in place. In these tests a new
scene is always a new place, so the 200-scene figure shows only the cost. As a further position inside the normal
proposal it changes neither the time nor, in these 100 and 200 scenes, the outcome; over the 1,600 scenes
(`trk_flow --extra-mm X`, the true position moved by X mm, against 1394 / 42 / 164): 10 mm 1415 / 36 / 149
(correct +21 -0), 40 mm 1421 / 36 / 143 (+32 -5), and a useless one at 150 mm 1382 / 41 / 177 (+3 -15, the price
of replacing the fourth position).

The numbers below are those of the first live test (engines Euler 4 + 8, before the clock floor).

- By kind, with `trk_flow` against the tracker alone: structures 35 / 4 / 1 against 1 / 9 / 30, everything 29 / 5 / 6
  against 7 / 4 / 29, hand 35 / 1 / 4 against 28 / 2 / 10.
- A proposal reaches the tracker 253 ms (median) after its pair was captured; running next to the tracker the
  networks take about 195 ms instead of 172.
- The tracker's search cycle is unchanged (p50 6.7 ms against 7.5); the cycle that tries the hypotheses takes 6.8 ms
  (median), at most 49 ms.
- About a third of the hint records are not used because they are older than 400 ms when the tracker next searches
  (a proposal finished after the tracker had already found the object).
- One run of each; the scenes are static and synthetic.

## How it works

Pose z = (q, p): rotation of the object in the rig frame and position of the model centroid.

- **Flow** (`model.py`). A vector field on SO(3) x R^3, trained by flow matching: the network regresses the
  velocity of the geodesic from the true pose (t = 0) to a source sample (t = 1). The source is centred on the true
  pose (34 degrees, 40 mm), so it cannot be sampled at inference; inference starts from a set of orientations at
  candidate positions. Solver: fixed steps from t = 1 to t = 0 (Euler by default, see above; `solver="rk4"` for
  Runge-Kutta).
- **Input.** 512 measured points within 0.16 m of a seed position, in the body frame of the current pose. Per
  point, 19 numbers: position, camera, the vector to the closest point of the CAD surface with its normal, the
  point-to-plane residual r, and r n, r (x cross n) (the terms of an ICP step). The closest-point table is a 128^3
  grid (`flow/checkpoints/table.npy`).
- **Network** (`model.FlowNet`). PointNet style, 1.18 M parameters. Outputs the velocity (6 numbers) and a per-point
  object / clutter logit.
- **Proposals** (`propose.py`). (1) Position: 32 seeds spread over the cloud, each integrated from a random rotation;
  the end positions are grouped and the 4 groups with the most object points are kept. (2) Pose: at each position
  the flow starts from 32 orientations spread over SO(3). (3) Verifier, then grouping (15 mm, 15 degrees); the best of
  each group goes to the tracker, highest score first, at most 16 (`TrackerCore::set_hints`, docs/tracker/DESIGN.md
  section 13).
- **Verifier** (`verifier.py`, 0.53 M parameters). Each end pose is refined by 6 point-to-plane steps against the
  table on its own 512 points, then scored from the residual features of the cloud and from how much of 256 model
  points the cloud explains. Poses below 0.85 are not handed over. It is trained on outputs of the flow itself,
  labelled by their error after the refinement. Rejecting is what helps; reordering alone does not.

## Synthetic data (`scene.py`, `make_data.py`)

Ray casting of the object mesh and clutter from both cameras (rig, intrinsics and work volume of the tracker), then a
sensor model: disparity noise (0.05 to 0.22 px, half of it correlated over 16 px; sigma_z grows with z^2), flying
pixels and holes at depth edges, holes at grazing angles, dropout patches, missing pixels, 1 mm quantization. Each
camera is rendered from a pose 0.15 degrees / 1 mm (sigma) off its nominal pose. Clutter is made of boxes, capsules
and cylinders. None of the noise parameters was fitted to recordings of the real cameras.

## Files

The folder is split by what the code is for. Each stage imports only `core/` and the stages above it in this table.

| folder | stage | files |
|---|---|---|
| `core/` | shared by every stage | `model.py` (constants, closest-point table and per-point features, `FlowNet`, the field, the solver, training pairs), `verifier.py` (refinement `icp`, `Verifier`), `rig.py` (cameras, work volume and object of the tracker configuration, cloud of a depth pair), `geom.py` (rotations) |
| `datagen/` | data generation | `scene.py` (synthetic scenes: clutter, sensor model, rendering), `make_data.py` (training shards and evaluation sets; reader of evaluation sets) |
| `training/` | training | `train.py` (flow matching of `FlowNet`, closest-point table), `train_verifier.py` (the verifier) |
| `reference/` | the pipeline in PyTorch | `propose.py` (depth pair -> hypotheses for the tracker): the definition of the pipeline that `export/` turns into graphs and that `evaluation/` and `training/` check models with on a workstation. Not what runs on the Jetson |
| `export/` | from checkpoint to ONNX graphs | `graphs.py` (ONNX graphs for TensorRT, `FastNet`: the rearranged network, inputs and reference outputs of scenes), `constants.py` (writes `deploy/constants.inc`) |
| `deploy/` | inference on the Jetson | `trk_flow.cpp`, `CMakeLists.txt`, `orientations.inc`, `constants.inc` (`trk_flow`: the inference process, C++, runs the TensorRT engines in float16 and feeds the tracker's hint buffer), `build_jetson.sh`, `graphs/` (the deployed ONNX graphs, Git LFS), `build_engines.sh` (builds and times the engines on the Jetson from a folder of graphs), `live.py` (the same process in Python with numpy and TensorRT, reference for `trk_flow`), `trt_run.py` (runs engines; numpy and `tensorrt` only) |
| `evaluation/` | evaluation and demo | `evaluate.py`, `compare.py` (tracker runs and the table; paired comparison with the exact sign test), `remote_eval.sh` (proposals on the GPU machine, tracker runs on the Mac), `trt_eval.py` (the evaluation set through the engines), `replay.py` (PyTorch on the engine inputs written by `trk_flow --dump`), `live_test.sh`, `live_eval.py` (live test on the Jetson without cameras, and its table), `demo.py` (viser demo) |
| `checkpoints/` | the released model (Git LFS) | `flow.pt`, `verifier.pt`, `table.npy` (closest-point table of the object): the defaults of `reference/`, `export/` and `evaluation/`. `deploy/graphs/` is their export |
| `tests.py` | | checks of the mathematics; `deploy/constants.inc`, `deploy/live.py` and `deploy/orientations.inc` against the Python code; the released table against the configured object |

The deployed path is `training/` (checkpoint) -> `export/` (ONNX graphs, then TensorRT engines built on the Jetson) ->
`deploy/` (`trk_flow` runs the engines). PyTorch is not on that path at run time: nothing in `deploy/` imports torch or
any other stage, and the Jetson needs only that folder, the engines and the tracker.
Generated files are not in git and not part of the code: `flow/data/` (scene sets) and `flow/runs/` (training
runs, exports, logs). To release a newly trained model, copy `flow/runs/NAME/model.pt` over the file in
`flow/checkpoints/`, export again into `flow/deploy/graphs/` and commit both.

This folder as described here is the branch `dev`. The branch `main` holds only what is needed to build and deploy:
`flow/deploy/` with the graphs.

The scripts of the experiments that the sections above cite
(`fewstep.py`, `simulate.py`, `jetson_time.sh`, `jetson_tune*.sh`, `jetson_fast*.sh`, `jetson_contention.sh`,
`jetson_idle.sh`, `live/fused_probe.cu`; paths of the flat layout before 2026-12-07), the animations (`anim/`) and `presentation/` were removed from `main` on
2026-12-06; they are on the branch `archive/pre-cleanup`. The one-step experiments (Beckmann transport, Riemannian
MeanFlow; negative results, nothing deployed) are on the branch `experiment/riemannian-beckmann-transport`
(`flow/BTM.md`, `flow/RMF.md` there).

Data is not in git: `flow/data/train` (24,000 scenes) and `flow/data/eval2` (1,600 scenes) are made again from their
seeds by the commands below.

## Run

```
uv run python -m flow.tests
uv run python -m flow.export.constants                                       # flow/deploy/constants.inc, after a change of a constant it holds (see "Changing the object")
uv run python -m flow.datagen.make_data train --n 24000                    # about 40 min on 8 cores, 1.0 GB
uv run python -m flow.datagen.make_data eval --per-cat 320 --out flow/data/eval2 --seed 770001
uv run python -m flow.training.train --make-table                           # closest-point table flow/checkpoints/table.npy (needs open3d; already in git)
# on the GPU machine (data and table copied there; see docs/MACHINE_CHANGES.md); FLOW_GPU_GB=7 limits the memory
python -m flow.training.train --run flow/runs/flow                             # 30,000 steps of 256; 47 steps/s on an RTX 4090
python -m flow.training.train_verifier --flow flow/runs/flow/model.pt --run flow/runs/verifier      # 15,000 steps, about 35 min
# release: cp flow/runs/flow/model.pt flow/checkpoints/flow.pt; cp flow/runs/verifier/model.pt flow/checkpoints/verifier.pt
# on the Mac
uv run python -m flow.evaluation.evaluate --eval flow/data/eval_demo          # proposals (about 50 min on an M2), tracker runs, table
uv run python -m flow.evaluation.compare flow/data/eval_A flow/data/eval_B    # paired comparison, first folder = reference
uv run python -m flow.evaluation.demo                                         # http://localhost:8090
# Jetson (ssh jetson): graphs, engines, then the evaluation set through the engines
uv run python -m flow.export.graphs --deploy --act tanh_gelu --out flow/deploy/graphs    # the graphs of trk_flow from flow/checkpoints (--stage1-steps, --pose-steps, --refine-steps: other sets, into another folder)
flow/deploy/build_engines.sh start NAME [DIR]                                # ~/flow_probe/NAME: engines and deploy.tsv (detached, 20 min); DIR default flow/deploy/graphs
# the deployed folder ~/flow_probe/p2rf3 was put together from the engines of three exports (tanh2, p2, rf3; docs/MACHINE_CHANGES.md);
# flow/deploy/graphs holds exactly those graphs (checked byte for byte), so one build from it gives the same set
# live path: tracker and inference process on the Jetson
tracker/tools/sync_to_jetson.sh && flow/deploy/build_jetson.sh          # ~/tracker/build, ~/flow_live/build/trk_flow
flow/evaluation/live_test.sh 8 0 "hints nohints" && uv run python -m flow.evaluation.live_eval    # 200 scenes with and without hints, about 20 min
# by hand on the Jetson, next to d435_capture and trk_tracker:
#   ~/flow_live/build/trk_flow --config ~/tracker/config/tracker.json --engines ~/flow_probe/p2rf3
```

The demo shows the stored Runge-Kutta run (`flow/data/eval_demo`) and calls the solver explicitly.

The copy of this folder on the GPU machine (`~/tracking-flow`, `docs/MACHINE_CHANGES.md`) still has the flat layout
of before 2026-12-07; `evaluation/remote_eval.sh` calls the modules by their new names, so copy `flow/` there again
before using it.

An evaluation folder holds links to `scenes.bin`, `meta.npz` and `baseline.csv` of the scene set
(`flow/evaluation/remote_eval.sh` makes them). Compare models through the tracker, not on the validation numbers of the
trainer: three times a model that looked better on validation was not better through the tracker.

## Changing the object

The tracker is model-agnostic: it builds its structures from the file named in `tracker/config/tracker.json`. The
flow module is not: the networks are trained on renderings of one object, and the checkpoints, the closest-point
table and the ONNX graphs are of that object (`models/test_object`, 103 x 93 x 68 mm, 74 mm from the centroid to
the farthest point). A new CAD model means the steps below, in this order. Not done so far with a second object.

1. **Model files.** `uv run python model_tools/make_model.py path/to/part.step` writes `models/part.stl`,
   `part.model` and `part.model.json` (docs/model_tools/README.md).
2. **Configuration.** Set `model_file` and `mesh_file` in `tracker/config/tracker.json`. This is the only place
   that names the object: the tracker reads it, `trk_flow` gets the centroid through the tracker library, and
   `flow/core/rig.py` reads the same two entries (mesh for the rendering and the table, model points, centroid) with
   the camera poses and the work volume. To keep the tracker's file as it is, name another configuration with
   `FLOW_TRACKER_CONFIG=path/to/other.json` (every `flow` command; relative to the repository root or absolute).
3. **Sizes.** The constants below were chosen for the test object. An object of about the same size needs no
   change; for another size, change them before step 4, because they are trained into the model.

   | constant | value | file | meaning |
   |---|---|---|---|
   | `SET_RADIUS` | 0.16 m | `core/model.py` | points within this distance of a seed are the input |
   | `SEED_MAX` | 0.08 m | `core/model.py` | training seeds lie within this distance of the centroid |
   | `TABLE_HALF`, `TABLE_G` | 0.20 m, 128 | `core/model.py` | half-width and cells of the closest-point table (3.1 mm cells); outside it the lookup is constant |
   | `POS_SCALE`, `SIGMA_POS`, `RES_SCALE` | 0.1 m, 0.4, 0.03 m | `core/model.py` | units of the translation, width of the source, unit of the residuals |
   | 0.13 m, 0.02 m | | `core/model.py`, `features()` | the "near the centroid" feature (not named) |
   | `STORE_RADIUS`, `MAX_PTS` | 0.26 m, 6144 | `datagen/make_data.py` | points kept per training scene; `STORE_RADIUS` must be at least `SET_RADIUS + SEED_MAX` |
   | `SEED_CELL`, `CENTER_TOL`, `GROUP_TOL_M`, `GROUP_TOL_DEG` | 0.03 m, 0.03 m, 0.015 m, 15 degrees | `reference/propose.py` | seed cells, grouping of positions and of hypotheses |
   | `d0`, `d1` of `icp()` | 0.020 m, 0.008 m | `core/verifier.py` | correspondence distances of the refinement |
   | hand, rod and clutter sizes; `sample_pose` | | `datagen/scene.py` | the hand is sized to hold the test object; depth range 0.27 to 0.72 m |

   `MIN_SCORE` (0.85, `reference/propose.py`) was chosen on scenes of the test object; choose it again in step 7.
   After a change of `SET_RADIUS`, `N_POINTS`, `MIN_SCORE`, the image size, the stride or a constant of the
   "Sizes and tolerances" block of `propose.py`: `uv run python -m flow.export.constants` (step 9 says why).
4. **Table.** `uv run python -m flow.training.train --make-table` writes `flow/checkpoints/table.npy` from the
   configured mesh, relative to the centroid of the model points. Also needed after `make_model.py` was run again on
   the same part with other `--points` or `--seed`: the centroid moves with the points.
5. **Data.** Delete `flow/data/train` first (`make_data train` keeps the shards it finds), then the two
   `flow.datagen.make_data` commands of "Run". The existing evaluation sets (`eval2`, `eval_demo`, `eval3`) and
   their `baseline.csv` are of the old object.
6. **Training.** `flow.training.train`, then `flow.training.train_verifier`, on the GPU machine with the new table
   and data. The verifier checkpoint holds 256 model points taken from the table.
7. **Evaluation and release.** `flow.evaluation.evaluate` on the new evaluation set; copy the two `model.pt` to
   `flow/checkpoints/` ("Run").
8. **Graphs and engines.** `flow.export.graphs --deploy --act tanh_gelu --out flow/deploy/graphs`, then
   `flow/deploy/build_engines.sh start NAME` on the Jetson.
9. **Jetson.** `tracker/tools/sync_to_jetson.sh` (copies `tracker/` with the configuration and `models/`), then
   `flow/deploy/build_jetson.sh`; run `trk_flow --engines ~/flow_probe/NAME`.
10. **Check.** `uv run python -m flow.tests`, then commit `models/`, the configuration, `flow/checkpoints/`,
    `flow/deploy/graphs/` and, if it changed, `flow/deploy/constants.inc`.

Derived, nothing to edit:

- Centroid, model points, mesh, camera poses and work volume: from the configuration, in Python (`Rig`) and in
  `trk_flow` (tracker library).
- The constants of `trk_flow.cpp` that the Python code also has (seeds, positions, orientations, points per set,
  hints, `SET_RADIUS`, seed cell, minimum score, grouping tolerances, stride, cloud size): `trk_flow.cpp` includes
  `flow/deploy/constants.inc`, which `flow.export.constants` writes from `core/model.py`, `core/rig.py` and
  `reference/propose.py`. The file is in git because the Jetson gets only `flow/deploy/`; `flow.tests` fails if it is
  not the one the code gives. The sizes of the engine tensors are checked by `trk_flow` when it starts.
- `flow/export/graphs.py`, `flow/evaluation/replay.py` and `trt_eval.py` take their sizes from `propose.py` and
  `model.py`.

Not derived:

- **The ONNX graphs and the engines** contain the closest-point table (128^3 x 6 numbers in each graph), the
  verifier's model points, the solver steps and the constants of `core/model.py` (`SET_RADIUS`, `RES_SCALE`,
  `POS_SCALE`, `TABLE_HALF`) as constants. Nothing reads them back out, and the graphs carry no name of the object:
  a changed object or constant reaches the Jetson only through steps 4 to 9. `deploy.json` next to the graphs
  records only the solver steps and the activation.
- **`table.npy` and the checkpoints** do not say which object they are of. `flow.tests` checks that the model points
  of the configured object lie on the surface in `flow/checkpoints/table.npy` (within one cell); it cannot check
  the two networks.
- **`flow/deploy/live.py`** runs on the Jetson without the rest of `flow/` and keeps its own copies of the
  constants; `flow.tests` compares them with the code.
- **Camera intrinsics and image size** (`INTR`, `W`, `H` in `core/rig.py`) are those of the two cameras of this
  rig, used for the rendering and the cloud in Python; the tracker and `trk_flow` take theirs from the capture
  buffer or the tracker library. They belong to the rig, not to the object.
- `flow/evaluation/demo.py` shows `models/rig.stl` if it is there (display only).

## Fresh scenes and robustness (2026-11-28 and 29)

A second set of 1,600 scenes (`flow/data/eval3` on the GPU machine, seed 880001, 320 per kind), used for no choice of
any kind, and sets of the same seed in which one property of the scenes is changed (`flow.datagen.make_data eval --ext-scale,
--noise-scale, --depth-scale, --edge`; the random numbers are the same, so the scenes differ only in that property).
Deployed configuration in PyTorch (Euler 2 + 2, 3 refinement steps, threshold 0.85); correct / wrong / none; tracker
runs on the GPU machine (`trk_hint_eval` built there; same output as the Mac build).

| scenes | flow + verifier + ICP | classical search |
|---|---|---|
| as trained (camera poses off by 0.15 degrees, 1 mm sigma) | 1356 / 55 / 189 | 937 / 139 / 524 |
| camera poses exact | 1374 / 49 / 177 | 944 / 156 / 500 |
| camera pose error x 2 (0.3 degrees, 2 mm) | 1164 / 76 / 360 | 820 / 140 / 640 |
| x 4 (0.6 degrees, 4 mm) | 435 / 247 / 918 | 330 / 276 / 994 |
| x 8 (1.2 degrees, 8 mm) | 40 / 198 / 1362 | 44 / 265 / 1291 |
| disparity noise x 2 | 1102 / 28 / 470 | 809 / 87 / 704 |
| disparity noise x 3 | 802 / 14 / 784 | 576 / 61 / 963 |
| depth scale: camera A 1 % far, camera B 1 % near | 573 / 28 / 999 | 410 / 63 / 1127 |
| depth scale 2 % | 61 / 50 / 1489 | 53 / 60 / 1487 |
| object anywhere in the work volume and the images (no margins) | 1286 / 51 / 263 | 898 / 132 / 570 |

By kind on the fresh set (flow, classical in brackets): clean 320 (315), hand 252 (223), rod 319 (288), structures
288 (47), everything 177 (64).

- The figure on fresh scenes is about 45 correct poses lower and 15 wrong ones higher than on `eval2` (three seeds of
  the same configuration there: 1407 / 35 / 158, 1396 / 40 / 164, 1400 / 43 / 157). The advantage over the classical
  search is the same.
- What the pipeline does not tolerate is the two cameras disagreeing: pose errors of 0.6 degrees and 4 mm per camera,
  or depth scales 2 % apart, remove most correct poses, and the wrong poses rise. The classical search falls at the
  same rate, so the limit is in the tracker's ICP and fit check on the merged cloud, not in the proposals. The
  tracker's calibration (`trk_calib`) is the remedy; it was not available in the camera run (see "Not done").
- More depth noise costs correct poses but not wrong ones.
- On the fresh set: Runge-Kutta 4 + 4 with 6 refinement steps 1376 / 52 / 172 (against deployed +48 -28, p = 0.03);
  Euler 4 + 4 with 6 refinement steps 1362 / 62 / 176 (+40 -34); no verifier 1325 / 170 / 105; threshold 0.5:
  1363 / 81 / 156; 0.7: 1366 / 65 / 169; 0.95: 1341 / 36 / 223. The threshold 0.85 is not at a special point; lower
  and higher trade correct poses against wrong ones as on `eval2`.
- Verifier trained on the outputs of the deployed solver (`verifier --flow-steps 2 --refine-steps 3`): 1353 / 58 /
  189 on the fresh set, 1399 / 39 / 162 on `eval2`. A second seed of the standard verifier: 1346 / 55 / 199 and
  1398 / 35 / 167. Neither differs from the deployed verifier (all p > 0.09); the deployed one is kept.

## What was tried and left out

The code of everything below is in git at the commit "Checkpoint: verifier, encoder and training experiments"
(c8f5bc9) and was removed after it. Figures are correct / wrong / none on the 1,600 scenes; the frozen flow without
the verifier is 1359 / 142 / 99, and two seeds of it differ by +31 -34 scenes (the noise floor).

- **First flow model** (network predicts the remaining motion, Euler steps with end-point corrections): 318 / 46 /
  36 on an earlier 400-scene set, against 327 / 44 / 29 for the frozen flow there.
- **RNODE** (Finlay et al., arXiv 2002.02798: likelihood training with kinetic and Jacobian regularizers). Did not
  train from scratch; as fine-tuning it was at best neutral. The frozen flow is its network trained with the
  flow-matching warm start alone.
- **Verifier threshold.** Reorder only 1344 / 163 / 93; 0.5: 1403 / 62 / 135; 0.7: 1407 / 51 / 142; 0.85:
  1407 / 42 / 151; 0.95: 1389 / 32 / 179.
- **Solver** (without the verifier). Euler x 8 equals RK4 x 4 at half the evaluations (1364 / 142 / 94); Euler x 4
  in both stages is 1346 / 151 / 103. The verifier is trained on Euler x 4 outputs.
- **Encoders.** Lean Point Networks (Le et al., arXiv 1907.00960): 1345 / 177 / 78. LitePT (Yue et al., arXiv
  2512.13689), small: 1355 / 167 / 78 with cells in the body frame, 1351 / 184 / 65 with cells in the rig frame.
  Both better on validation, no more correct poses through the tracker, significantly more wrong ones; with the
  verifier they equal the frozen model (1402 / 78 / 120, 1415 / 51 / 134, 1413 / 50 / 137).
- **Training recipe** (all within the noise floor unless noted): logit-normal or beta time sampling, 30 % uniform
  source, loss normalization, wider source, weight decay, weight averaging; mask-gated pooling was worse (1274 / 182 /
  144).
- **Data.** 2 and 3 times the scenes, and added hand and heavy-clutter scenes: no change.

## Not done

- No real data. The noise model is a guess; the result says the approach is worth real recordings, not that it works
  on them.
- The live path was validated only with synthetic static scenes played into the pair buffer. One run with the
  cameras (2026-11-28, object on a shelf near the edge of the work volume, no calibration file, no background map):
  the proposals take the same time as with synthetic scenes (networks 59 ms, capture to publication 81 ms), but only
  2 of 401 gave a hypothesis that passed the verifier and none was accepted; the tracker alone accepted a pose in
  under 1 % of its cycles. `trk_calib` on that recording found no pose with either camera alone, and the two
  cameras' clouds of the static scene share no surface to align (2026-11-29), so the calibration error of the rig is
  not known; by the robustness sets, more than about 0.3 degrees would explain the result. `trk_flow` is not in `viewer/demo.sh`.
- On the M2 a whole proposal takes 1 to 3.6 s with the Runge-Kutta solver.
- No uncertainty output for the filter.
- The remaining wrong poses pass both the verifier and the tracker's fit check; most are in heavy clutter.
- One training run of each network, one object.
