# tracking-dev

Pose tracking of one known object with two Intel RealSense D435i on a Jetson Orin Nano.

**This is the branch `dev`: everything in `main` plus the development side of the flow module.**

| folder | what | document |
|---|---|---|
| `capture/` | camera capture process: synchronised depth pairs into a shared buffer | `docs/capture/README.md` |
| `tracker/` | the tracker (C++): search, ICP, fit check, filter, tools | `docs/tracker/README.md` |
| `flow/deploy/` | learned pose proposals on the Jetson: `trk_flow` (C++, TensorRT) and the deployed ONNX graphs | `docs/flow/README.md` |
| `flow/` (the rest) | development of the proposals, by stage: `core/` (model), `datagen/` (synthetic data), `training/`, `reference/` (the pipeline in PyTorch), `export/` (checkpoint to ONNX), `evaluation/`, `checkpoints/` (released model, Git LFS) | `docs/flow/README.md` |
| `viewer/` | live viewer and demo script (Mac) | `docs/viewer/DEMO.md` |
| `model_tools/` | a STEP or mesh file -> the tracker's representations of the object (`.stl`, `.model`, `.sdf`) | `docs/model_tools/README.md` |
| `models/`, `assets/` | the test object and rig: tracker models, CAD, camera transforms | |
| `docs/` | design, test reports, deviations, machine log | |

## Setup

### Python (Mac or Linux workstation)

Python is managed by [uv](https://docs.astral.sh/uv/); there is no hand-made virtual environment and no
`requirements.txt`. The packages are listed in `pyproject.toml` and pinned in `uv.lock` (Python 3.12).

```
git lfs install                                     # once per machine: checkpoints and ONNX graphs are in Git LFS
curl -LsSf https://astral.sh/uv/install.sh | sh     # once, if uv is not installed (or: brew install uv)
uv sync                                             # installs Python 3.12 if needed and the pinned packages
uv run python -m flow.tests                         # check: 8 tests pass
```

Run everything from the repository root through `uv run`, which uses that environment without activating anything:

```
uv run python viewer/viewer.py --host 192.168.55.1
uv run python model_tools/make_model.py assets/test_object.step --out models
uv run python -m flow.evaluation.demo
```

- Add or change a package: `uv add NAME` (or edit `pyproject.toml`), then commit `pyproject.toml` and `uv.lock`.
- uv keeps its environment in `.venv/` (ignored by git); delete the folder and run `uv sync` to rebuild it.
- The Jetson does not use uv: `flow/deploy/live.py` and `flow/deploy/trt_run.py` run there with the system `python3` of JetPack
  (numpy and `tensorrt` only).
- The GPU machines used for training have their own environment (`docs/MACHINE_CHANGES.md`).

### C++

Three programs, all CMake (3.16 or newer) and C++17. Eigen and nanoflann are in `tracker/third_party/`; nothing else
is downloaded.

**On the Jetson** (the live system; the folders sit side by side in the home directory as `~/capture`, `~/tracker`,
`~/models`, `~/flow_live`):

```
# capture: needs librealsense2 (2.59.1 in ~/.local on the Jetson)
cd ~/capture
cmake -S . -B build -DCMAKE_PREFIX_PATH=$HOME/.local -DCMAKE_BUILD_TYPE=RelWithDebInfo && make -C build -j6

# tracker: needs ~/capture next to it (it builds the capture library from source)
cd ~/tracker
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && make -C build -j6

# trk_flow, the inference process of the flow module: needs TensorRT and CUDA from JetPack, and ~/tracker
cd ~/flow_live
cmake -S . -B build -DTRACKER_DIR=$HOME/tracker && make -C build -j6
```

From the Mac, two scripts copy the sources to the Jetson (`ssh jetson`) and run the last two builds:

```
tracker/tools/sync_to_jetson.sh        # tracker/ and models/ -> ~/tracker, ~/models; builds the tracker
flow/deploy/build_jetson.sh            # flow/deploy/ -> ~/flow_live; builds trk_flow
```

### Engines of the flow module

`trk_flow` runs TensorRT engines. Engines are specific to the device and the TensorRT version, so they are not in
git; the ONNX graphs they are built from are (`flow/deploy/graphs/`, seven graphs, 365 MB, Git LFS):

```
git lfs pull                                        # if the clone was made without git-lfs
flow/deploy/build_engines.sh start deployed         # copies the graphs to ~/flow_probe/deployed on the Jetson and builds
                                                    # float16 engines there with trtexec (detached, about 20 min)
flow/deploy/build_engines.sh fetch deployed         # prints the timings once the build is done
```

**On the Mac** (unit tests and offline tools only; the live programs need Linux, the cameras and TensorRT). Needs
CMake and Ninja (`brew install cmake ninja`):

```
cmake -S capture -B capture/build-mac -G Ninja -DCMAKE_DISABLE_FIND_PACKAGE_realsense2=ON && ninja -C capture/build-mac
./capture/build-mac/capture_tests                    # 20 tests

cmake -S tracker -B tracker/build-mac -G Ninja && ninja -C tracker/build-mac
(cd tracker && build-mac/trk_tests)                  # 26 tests
```

`tracker/build-mac/trk_hint_eval` is the program `flow.evaluation.evaluate` runs, so the tracker build is needed before the
evaluations of the flow module. The tracker build targets the processor it is built on; when the programs are
built on one machine and run on another, add `-DTRK_TUNE=OFF`.

## Run on the Jetson

```
~/capture/build/d435_capture --config ~/capture/capture.conf &                     # depth pairs
cd ~/tracker && build/trk_tracker --config config/tracker.json &                   # the tracker
build/trk_bridge --config config/tracker.json &                                    # telemetry for the viewer
~/flow_live/build/trk_flow --config ~/tracker/config/tracker.json --engines ~/flow_probe/deployed   # pose proposals while the tracker searches
```

On the Mac, `viewer/demo.sh` starts capture, tracker, bridge and the viewer in one step (`docs/viewer/DEMO.md`); it
does not start `trk_flow`.

Details, sanitizer builds and options: `docs/capture/README.md`, `docs/tracker/README.md`, `docs/flow/README.md`.
Changes made on the machines (Jetson, GPU machines): `docs/MACHINE_CHANGES.md`.

## Branches

| branch | what |
|---|---|
| `main` | deployment only: the C++ programs, the object models, the deployed ONNX graphs, the viewer. Clone, build, deploy |
| `dev` | `main` plus the development side of the flow module: data generation, training, the PyTorch reference pipeline, export, evaluation, the released checkpoints (Git LFS) |
| `archive/with-test-logs` | the state before the staged layout, with the test logs that the test reports cite |
| `archive/with-rs-investigation` | with `rs_investigation/`: the camera measurements the capture design is based on, and the `cpuload` tool the capture acceptance tests run from `~/rs_investigation` on the Jetson |
| `archive/pre-cleanup` | with the earlier experiment scripts, animations and presentation figures |
| `experiment/riemannian-beckmann-transport` | one-step pose-stage experiments; negative results, nothing from them is deployed |

Generated data and logs are never in git (`flow/data/`, `flow/runs/`, `tracker/logs/`, `capture/test_logs/`,
`viewer/demo_logs/`).
