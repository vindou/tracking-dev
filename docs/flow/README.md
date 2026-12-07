# flow: learned pose proposals for the tracker

A network trained only on synthetic depth data proposes where the object is, a second small network rejects the
proposals it does not believe, and the tracker's own ICP and fit check decide.

Status: evaluated on synthetic scenes through the tracker core on the Mac, and live on the Jetson: an inference
process (`flow/deploy/trk_flow`, C++ with TensorRT) feeds the tracker's hint buffer while the tracker searches, tested
with synthetic scenes played into the pair buffer (about 175 ms per depth pair). Not tested with the cameras or on
real data (see "Not done").

**This is the branch `main`: only what is needed to build and run the proposals on the Jetson** (`flow/deploy/`).
Training, data generation, the PyTorch reference pipeline, export and evaluation, and the full account of the
results and of what was tried, are on the branch `dev` (`docs/flow/README.md` there). Scripts and modules named below
that are not in `flow/deploy/` (`flow/evaluation/...`, `flow/export/...`, `flow/reference/...`) are on `dev`.

## Files (`flow/deploy/`)

| file | what |
|---|---|
| `trk_flow.cpp`, `CMakeLists.txt`, `orientations.inc` | `trk_flow`: the inference process (C++). Runs the TensorRT engines in float16 and writes pose hypotheses into the tracker's hint buffer while the tracker searches |
| `build_jetson.sh` | copies this folder to the Jetson (`~/flow_live`) and builds `trk_flow` against `~/tracker` |
| `graphs/` | the deployed ONNX graphs (Git LFS): `stage1e` (position stage), `stage2e`, `refine`, `score` (pose stage, refinement, verifier) and their one-position versions `stage2e1`, `refine1`, `score1`; `deploy.json` (their settings) |
| `build_engines.sh` | copies a folder of graphs to the Jetson and builds the float16 engines there with `trtexec` |
| `live.py`, `trt_run.py` | the same process in Python (numpy and `tensorrt` of JetPack, no torch): reference for `trk_flow` |

## Build and run

```
git lfs pull                                        # the graphs, if the clone was made without git-lfs
tracker/tools/sync_to_jetson.sh                     # ~/tracker, ~/models on the Jetson; builds the tracker
flow/deploy/build_jetson.sh                         # ~/flow_live/build/trk_flow
flow/deploy/build_engines.sh start deployed         # ~/flow_probe/deployed: engines (detached, about 20 min)
flow/deploy/build_engines.sh fetch deployed         # timings, once done
# on the Jetson, next to d435_capture and trk_tracker:
~/flow_live/build/trk_flow --config ~/tracker/config/tracker.json --engines ~/flow_probe/deployed
```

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
