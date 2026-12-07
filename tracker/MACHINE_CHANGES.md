# Changes made on the Jetson and on the Mac

Nothing was installed or removed as a system package, and no firmware or kernel was changed on either machine. One
system setting was changed on the Jetson, with `sudo`, at the user's request (2026-11-26): the power mode, from 25W
(GPU up to 918 MHz) to MAXN_SUPER (`sudo nvpmodel -m 2`, GPU up to 1020 MHz; no reboot was needed; the mode persists
across reboots; back with `sudo nvpmodel -m 1`). All timings recorded before that were taken in the 25W mode.
A second setting was changed with `sudo` at the user's request (2026-11-27): the lowest GPU clock, from 306 MHz to
1020 MHz (`echo 1020000000 | sudo tee /sys/class/devfreq/17000000.gpu/min_freq`), so that the clock does not drop
while the inference process waits (flow/jetson_contention.sh: a proposal after 0.7 s of idle took 148 ms of network
time, 96 ms with the floor). Idle board power rose from 3.1 W to 4.4 W.

Since 2026-11-27 a systemd unit sets this floor at every boot (installed with `sudo` at the user's request):
`/etc/systemd/system/gpu-clock-floor.service`, enabled, ordered after `nvpmodel.service` (which writes a floor of 0
at boot). Checked with a reboot (the only one made for this work): 1020 MHz floor and MAXN_SUPER were back.
`sudo systemctl stop gpu-clock-floor` puts the floor back to 306 MHz until the next boot; remove with
`sudo systemctl disable --now gpu-clock-floor && sudo rm /etc/systemd/system/gpu-clock-floor.service`.

The Jetson has no clock battery: at that reboot its date went back (to 2023-11-21), so files built before it looked
newer than the sources and `make` skipped them. `~/tracker/build` and `~/flow_live/build` were deleted and built
again from the current sources (26 unit tests pass there).

`flow/jetson_idle.sh` (2026-11-27) changes four settings with `sudo` for the length of one test condition each and
puts them back after every condition and at exit: the CPU governor (`schedutil`), the deep CPU idle state (enabled),
GPU runtime power management (`auto`) and the memory clock (not locked).
Everything else below is in the user's home directory or the repository.

## Jetson (`ssh jetson`, home `/home/gchang`)

| Path | What | Size | Remove with |
|---|---|---|---|
| `~/tracker/` | copy of `tracker/` (by `tools/sync_to_jetson.sh`) with three builds: `build/`, `build-tsan/`, `build-asan/` (ASan + UBSan) | 1.5 GB | `rm -rf ~/tracker` (stops the demo) |
| `~/tracker/third_party/` | Eigen and nanoflann headers, copied from the Mac (part of the sync) | | with `~/tracker` |
| `~/models/` | object and rig models (`test_object.model`, `.stl`, `rig.stl`) | 5.3 MB | `rm -rf ~/models` (stops the demo) |
| `~/tracker_logs/` | logs of all Jetson-side test runs (copied to `tracker/logs/` on the Mac) | 20 MB | `rm -rf ~/tracker_logs` |
| `~/tracker_data/` | recorded and synthetic pair files (`*.trk`) and cloud dumps (`*.csv`): T4/T5/T6 recordings, real-scene recordings (`real_static_1`, `held_top`, `look`, `now`), synthetic replay file | 1.8 GB | `rm -rf ~/tracker_data` |
| `~/tracker/config/bgmap_real.bin` | **deleted** by the sync script (rsync `--delete`, D45); it was made by the T6 real-scene run and not used by any test. Make a new map before the demo (`DEMO.md`) | | |
| `~/flow_probe/` (2026-11-20) | two ONNX files of the flow network (untrained weights) and the `trtexec` logs of the timing run (`trt_k16.log`, `trt_k32.log`) | 10 MB | `rm -rf ~/flow_probe` |
| `~/tracker_bench/` (2026-11-26) | a second copy of `tracker/` with its own builds (`build-generic`, `build-tuned`, `build-lto`, `build-tsan`) and the results of the CPU benchmark (`tracker/tools/bench_cpu_jetson.sh`); the demo copy `~/tracker` is not touched by it | about 1 GB | `rm -rf ~/tracker_bench` |
| `~/flow_live/` (2026-11-26) | copy of `flow/live/` and its build (`build/trk_flow`, with its own build of the tracker libraries); links TensorRT and CUDA of JetPack, nothing installed | 5 MB | `rm -rf ~/flow_live` |
| `~/flow_probe/frozen/` (2026-11-25) | ONNX graphs of the frozen flow and verifier (`flow/export.py`), the TensorRT engines built from them (float32 and float16), inputs and outputs of three evaluation scenes, `trtexec` logs (`flow/jetson_time.sh`). Engines of the timing experiments (`flow/jetson_tune.sh`: parts of one evaluation, builder levels 3 to 5, mixed precision) are in the same folder. Graphs and engines of the rearranged network (2026-11-26, `flow/jetson_fast.sh`: `parts/evalx_*`, `stage1f`, `stage2f`, `stage1e`, `stage2e`, `stage2e1`) are there too. `trt_run.py` and `trt_eval/` (2026-11-26, `flow/trt_eval.py`: inputs and outputs of the 1,600 evaluation scenes, 0.5 GB) are there too. Only `trtexec` and `python3 trt_run.py` (the `tensorrt` module and `libcudart` of JetPack) were run; nothing installed. Added for the live path: `live.py`, `trt_eval/scenes.bin` (the 1,600 evaluation scenes, 2.6 GB), the hint files of the offline checks, and `live/` (logs and pose files of the live test) | 7.8 GB | `rm -rf ~/flow_probe/frozen` |
| `~/flow_probe/tanh/`, `~/flow_probe/relu/` (2026-11-27) | graphs and float16 engines of the inference process (`flow/jetson_deploy.sh`): the frozen weights with tanh-GELU (deployed) and the ReLU retrain (not adopted), each 7 engines, `deploy.tsv` and the hints of the 1,600 scenes; `~/flow_live/build/trk_flow` rebuilt | 0.8 GB each | `rm -rf ~/flow_probe/tanh ~/flow_probe/relu` |
| `~/flow_probe/contention/` (2026-11-27) | per-scene timings, clock readings and `tegrastats` power logs of the idle-clock experiment (`flow/jetson_contention.sh`); float32 engines of the ReLU model in `~/flow_probe/relu/` | 0.4 GB with the engines | `rm -rf ~/flow_probe/contention ~/flow_probe/relu/*.fp32.engine` |
| `~/flow_probe/tanh2/` (2026-11-27) | the deployed engines: tanh-GELU, Euler 4 + 2 (two pose-stage engines built there, the other five copied from `~/flow_probe/tanh`), and the hints of the 1,600 scenes | 0.7 GB with the graphs | `rm -rf ~/flow_probe/tanh2` |
| `~/flow_probe/idle/`, `~/flow_probe/runs/` (2026-11-27) | timings of the idle experiment; hints, timings and two engine dumps (0.5 GB each) of the runs for the engine-against-PyTorch comparison and the speed ideas; `refine*.fp32.engine` copied from `relu/` into `tanh/` and `tanh2/` | about 1.2 GB | `rm -rf ~/flow_probe/idle ~/flow_probe/runs ~/flow_probe/tanh*/refine*.fp32.engine` |
| `~/flow_probe/{tanh1,p2,p1,rf3,p2rf3,p2s1rf3,p1s1rf3,p2s1}/`, `~/flow_probe/idle2/`, `~/flow_probe/idle3/`, `~/flow_probe/cam/` (2026-11-28) | engine sets of the speed variants (one pose step, two and one position-stage steps, three refinement steps, and combinations): only the changed graphs and their engines are files (about 0.6 GB), the rest are links into `tanh2/` and each other; timings of the second and third idle rounds; `cam/`: 180 real pairs of the two cameras (object on a shelf, 219 MB), one cloud as CSV and the logs of the tracker and the inference process on the live cameras (the capture program was started and stopped again, nothing was changed); more hints, timings and the ReLU dump in `~/flow_probe/runs/` | about 1.5 GB | `rm -rf ~/flow_probe/{tanh1,p2,p1,rf3,p2rf3,p2s1rf3,p1s1rf3,p2s1,idle2,idle3,cam}` |
| in `~/flow_probe/cam/` (2026-11-29) | `avg.cpp`, `avg` (mean depth per pixel of a pair file; compiled against `~/tracker/build/libtrk_core.a`), `avg.bin`, `avg_now.bin`, `now.pairs` (180 pairs of the scene as it was, 257 MB; the capture program ran for about 30 s and was stopped), `capture_now.log`. `trk_calib` was run on `shelf.pairs` and wrote nothing | 0.3 GB | with `cam/` above |
| `~/flow_probe/p2rf3/` (2026-11-28, the deployed engines) | made self-contained: the links were replaced by copies of the engines (position stage from `p2/`, pose stage and verifier from `tanh2/`, refinement from `rf3/`), `deploy.json` written by hand; `~/flow_live/build/trk_flow` rebuilt (last-pose prior on by default, `--keepalive-ms`) | 428 MB | `rm -rf ~/flow_probe/p2rf3` (then `trk_flow` needs another `--engines` folder) |

Unchanged: `~/capture/` (capture program from the earlier task; only its existing build is run).

Shared-memory objects created while programs run (removed when they stop): `/d435_pairs` (capture), `/trk_pose`,
`/trk_cloud` (tracker).

## linbox01 (`chang940@linbox01`, shared RTX 4090; 2026-11-22 and 23, RNODE training)

| Path | What | Size | Remove with |
|---|---|---|---|
| `~/tracking-flow/` | copy of the `flow` sources needed for training, a Python 3.12 virtual environment with `torch` 2.15.0+cu132 (`.venv/`), the 12 training shards (`flow/data/train`, copied with `scp -r`), the closest-point table, all training runs (`flow/runs/`), run scripts and logs | 6.5 GB | `rm -rf ~/tracking-flow` |

Added on 2026-11-23 and 24 (encoder, verifier and training experiments), all inside `~/tracking-flow/`, which is now
14 GB: packages `open3d` 0.20.0 and `trimesh` 5.2.2 in `.venv/`; `models/` and `tracker/config/tracker.json` (copies,
for scene generation); generated data `flow/data/train2` (48,000 scenes), `train2a` (links into `train2`),
`train_hard` (24,000), `eval`, `eval2` and `eval_*` result folders; runs `flow/runs/{lpn, b_seed1, verifier, t_*,
litept_t, litept_s}`; `queue_runner2.sh`, `queue.txt`, `queue.log` (one training job at a time).

Added on 2026-11-24 (LitePT speed work), also inside `~/tracking-flow/`: `bench_all.sh`, `bench2.sh`, `bench3.sh`,
`wait_gpu.sh` (waits for free GPU memory), `bench*.jsonl`, `bench*.log`, `wait.log`, `eval_*.log`, `queue.txt.bak`,
run `flow/runs/litept_t_rig`, result folders `flow/data/eval_e2_litept_t*`. No package was installed.

Stopped on 2026-11-27: three shell loops left running from the RNODE work, none using the GPU: two that waited for
RNODE trainings to finish (started 2026-11-22 and 23) and `queue_runner2.sh` (started 2026-11-24, `queue.txt` empty
since then). The files are still there; `queue_runner2.sh` no longer runs lines appended to `queue.txt`.

Added on 2026-11-27, inside `~/tracking-flow/`: `rerun_rf3.sh` and `rerun_rf3.out` (the run `lb_rf3` again after it
ran out of GPU memory; it held `queue7_speed.sh` with SIGSTOP while it ran and released it afterwards).

Not yet updated to the cleaned code of 2026-11-25: `~/tracking-flow/flow/` still holds the old module names
(`rnode.py`, `infer_rnode.py`, `train_rnode.py`, ...). Before the next run there, copy `flow/*.py` again and copy
`flow/runs/rnode/model_fm.pt` to `flow/runs/flow/model.pt` and `flow/data/rnode_table.npy` to `flow/data/table.npy`.

Updated on 2026-11-26: `flow/{__init__,model,geom,propose,scene,make_data,verifier,train}.py` copied again (the cleaned code; the other old modules are still there), and `flow/runs/flow/model.pt` and `flow/data/table.npy` made as copies under the new names. (A field computation for portfolio figures ran there with a 2 GB memory limit; its script and output were removed again.)

Added on 2026-11-26 and 27 (speed runs), inside `~/tracking-flow/`: `queue_speed.sh` and `queue2_speed.sh` to
`queue6_speed.sh` with their `.out` and `.log` files (one job at a time, GPU memory capped at 4 to 4.5 GB), the
proposal folders `flow/data/eval_lb_*` (38, one per solver, activation or idea run), and the run `flow/runs/flow_relu`
(the one training of these two days: the frozen recipe with ReLU, 30,000 steps); `flow/*.py` copied again. No
package was installed.

Added on 2026-11-27 (investigation and speed ideas), inside `~/tracking-flow/`: `queue7_speed.sh`, `queue7.log`,
`queue7.out`; proposal folders `flow/data/eval_lb_{tanh_e2, e4_s1, e2_s1, e4_s2, e2_s2, relu_e4_s1, p1s1, p1s2, p1s3,
rf3, rf4, vp256, n256, distill1, p256, mid}` and `eval_rp_*` (replays of engine inputs, with the dumps copied from the
Jetson, 0.5 GB each); training runs `flow/runs/{few_distill1, flow_p256, flow_mid}` (GPU memory capped at 4 GB, started
only when that much is free; proposals capped at 2 GB); `flow/*.py` copied again. No package was installed.

Added on 2026-11-28 (fresh evaluation set, robustness sets, verifier runs), inside `~/tracking-flow/`: `judge/` (copy
of `tracker/{CMakeLists.txt, src, third_party, tests, config}` and `capture/`, a link to `models/`, and
`judge/tracker/build/` with `trk_hint_eval`, built with the system `g++` 11.5 and `cmake`, `-DTRK_TUNE=OFF
-DTRK_WERROR=OFF`; the tracker runs of the evaluations are now done here); `queue8.sh`, `queue8.log`, `queue8.out`;
scene sets `flow/data/eval3` and `eval3_{ext0, ext2, ext4, ext8, noise2, noise3, depth1, depth2, edge}` (2.5 GB each,
25 GB), result folders `flow/data/eval_q8_*`, `flow/data/gen_*.log`; training runs `flow/runs/{verifier_d,
verifier_s1}`; `flow/{scene, make_data, verifier, propose, evaluate, compare}.py` copied again. No package was
installed. Scene generation and the tracker runs use up to 8 and 4 cores at low priority (`nice`).

Nothing outside `~/tracking-flow/` was changed. The GPU is shared: two early runs at batch 128 ran out of memory
while another user's job was on it.

## Mac (repository `tracking-dev/`)

| Path | What | In git |
|---|---|---|
| `tracker/`, `viewer/`, `models/`, `assets/` | the deliverables | yes |
| `.venv/` | Python virtual environment: `viser`, `numpy`, `trimesh`, `cascadio`, `open3d` and their dependencies (500 MB) | ignored |
| `third_party_src/` | downloaded Eigen and nanoflann sources (164 MB) | ignored |
| `tracker/build-mac/` | Mac build of the tracker library, tools and unit tests | ignored |
| `capture/build-mac/`, `capture/build-mac-tsan/` | Mac builds of the capture library, needed to link the pair reader (no source change in `capture/`) | ignored |
| `viewer/demo_logs/` | logs of the demo runs (50 MB) | ignored |
| `.venv/` (2026-11-20, flow module) | added `torch` 2.15.0, `onnx`, `onnxscript` and their dependencies (`sympy`, `networkx`, `mpmath`, `filelock`, `fsspec`, `protobuf`, `ml_dtypes`, `onnx_ir`) | ignored |
| `flow/` | flow module (source in git); `flow/data/` (synthetic training and evaluation scenes, about 1.7 GB) and `flow/runs/` (trained model, ONNX files) | source yes, data and runs ignored |
| `flow/data/rnode_table.npy`, `flow/data/eval_rnode*`, `flow/data/eval_smooth_*`, `flow/runs/rnode/`, `flow/runs/abl/` (2026-11-23, RNODE) | closest-point table (48 MB), evaluation folders (links to `flow/data/eval` plus hint files), models copied back from linbox01, ablation results | ignored |
| `.venv/` (2026-11-23) | added `pypdf` (to read a paper) | ignored |
| `flow/data/eval2/`, `flow/data/eval_e2_*`, `flow/data/eval_fm_euler*`, `flow/runs/verifier/` (2026-11-24) | 1,600-scene evaluation set (2.6 GB), one result folder per evaluated configuration (links plus hint files), verifier model copied back from linbox01; `flow/data/` is now 4.2 GB | ignored |
| `.venv/` (2026-11-24, animations in `flow/anim/`; they also read fonts and run `latex` from the existing TeX Live, nothing installed there) | added `manim` 0.22.1 (Manim Community) and its dependencies: `av`, `beautifulsoup4`, `cloup`, `Cython`, `decorator`, `glcontext`, `isosurfaces`, `ManimPango`, `mapbox_earcut`, `moderngl`, `moderngl-window`, `pycairo`, `pydub`, `pyglet`, `pyglm`, `pyobjc-core`, `pyobjc-framework-Cocoa`, `scipy`, `screeninfo`, `skia-pathops`, `soupsieve`, `srt`, `svgelements`, `watchdog`. No installed package changed version. Nothing system-wide: ffmpeg, cairo, pango and LaTeX were already present. `.venv/` is now 1.5 GB | ignored |
| `.venv/` (2026-12-07) | now made by `uv sync` from `pyproject.toml` and `uv.lock` (uv 0.10.2, already installed in `~/.local/bin`); packages not listed there were removed from it (`manim`, `pypdf` and their dependencies) | ignored |
| `flow/anim/media/` (2026-11-24) | rendered animation videos and manim's intermediate files | ignored |
| `flow/data/eval_demo/` (2026-11-25) | proposals of the frozen model (baseline network + verifier at 0.85) made on the Mac for the 1,600 scenes, tracker results, and the demo's cache of field plots (`fields/`, grows as scenes are viewed) | ignored |
| `flow/runs/flow/model.pt`, `flow/data/table.npy` (2026-11-25, cleanup of `flow/`) | copies of `flow/runs/rnode/model_fm.pt` and `flow/data/rnode_table.npy` under the names the cleaned code uses (the frozen model). The old runs (`flow/runs/a`, `abl`, `rnode`) and the result folders of the experiments (`flow/data/eval_e2_*`, `eval_fm_*`, `eval_rnode*`, `eval_smooth_*`, `eval_c4`) are no longer used by the flow code and can be deleted, except `eval_e2_base` and `eval_e2_ver85`, which `flow/anim/precompute.py` reads | ignored |
| `flow/runs/export/` (2026-11-25) | ONNX graphs of the frozen model, scene inputs and PyTorch reference outputs, and the outputs and logs fetched from the Jetson (1.5 GB with the graphs of the timing experiments and of the rearranged network) | ignored |
| `flow/runs/trt_eval/`, `flow/data/eval_trt_fp32`, `flow/data/eval_trt_fp16`, `flow/data/eval_euler8*` (2026-11-26) | inputs and outputs exchanged with the Jetson for the evaluation through TensorRT (568 MB), its result folders, and the result folders of the solver and simulation runs | ignored |
| `flow/runs/live/`, `flow/data/eval_live_np`, `flow/data/eval_live_cpp` (2026-11-26) | logs and pose files of the live test fetched from the Jetson (53 MB), result folders of the offline checks of the inference process | ignored |
| `flow/runs/export_tanh/`, `flow/runs/export_relu/`, `flow/runs/flow_relu/`, `flow/data/eval_lb_*`, `flow/data/eval_jet_*`, `flow/runs/cpuopt/`, `tracker/build-opt*`, `tracker/build-ref`, `tracker/build-prof` (2026-11-26 and 27) | graphs of the inference process (0.7 GB), the ReLU model copied back from linbox01, result folders of the solver, activation and idea runs (proposals from linbox01, links plus hint files) and of the runs through the Jetson engines, results and separate builds of the tracker CPU work | ignored |
| `flow/runs/export_tanh2/`, `flow/runs/contention/`, `flow/runs/live_{frozen,tanh_nofloor,tanh_floor,tanh2_floor}/` (2026-11-27) | graphs of the deployed engines (Euler 4 + 2), results of the idle-clock experiment, copies of the live-test results per engine set | ignored |
| `flow/runs/export_{tanh1,p2,p1,rf3}/`, `flow/runs/dumps/`, `flow/runs/idle/`, `flow/runs/idle2/`, `flow/runs/live_*`, `flow/data/eval_rp_*`, `flow/data/eval_jet_*`, `flow/data/eval_lb_*`, `flow/data/jet_runs.log` (2026-11-27 and 28) | graphs of the speed variants (1.5 GB), engine dumps from the Jetson (0.5 GB each), idle-experiment timings, live-test results per configuration (`live_oldbin_default`: the run that still used the old tracker binary), PyTorch replays of the dumps, result folders of the Jetson and linbox01 runs | ignored |
| `.gitignore` | entries for `.venv/`, `third_party_src/`, `viewer/poses.csv`, `viewer/demo_logs/` | yes |

Note: `.gitignore` also ignores `*.log` and `*.out`, so most files in `tracker/logs/` would not be committed as they
are. Add `!tracker/logs/**` to `.gitignore` if the logs should go into the repository.
