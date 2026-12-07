# tracking-dev

Pose tracking of one known object with two Intel RealSense D435i on a Jetson Orin Nano.

| folder | what | start with |
|---|---|---|
| `capture/` | camera capture process: synchronised depth pairs into a shared buffer | `capture/README.md` |
| `tracker/` | the tracker (C++): search, ICP, fit check, filter, logs, tools | `tracker/README.md` |
| `flow/` | learned pose proposals for the tracker in search state. Split by stage: `core/` (model), `datagen/` (synthetic data), `training/`, `reference/` (the pipeline in PyTorch, for export and evaluation), `export/` (checkpoint to ONNX graphs and TensorRT engines), `deploy/` (inference on the Jetson: C++ with TensorRT), `evaluation/` | `flow/README.md` |
| `viewer/` | live viewer and demo script | `viewer/DEMO.md` |
| `models/`, `assets/` | the test object and rig: tracker models, CAD, camera transforms | |

## Setup

### Python (Mac or Linux workstation)

Python is managed by [uv](https://docs.astral.sh/uv/); there is no hand-made virtual environment and no
`requirements.txt`. The packages are listed in `pyproject.toml` and pinned in `uv.lock` (Python 3.12).

```
curl -LsSf https://astral.sh/uv/install.sh | sh     # once, if uv is not installed (or: brew install uv)
uv sync                                             # installs Python 3.12 if needed and the pinned packages
uv run python -m flow.tests                         # check: 8 tests pass
```

Run everything from the repository root through `uv run`, which uses that environment without activating anything:

```
uv run python viewer/viewer.py --host 192.168.55.1
uv run python tracker/tools/make_model.py --step assets/test_object.step --out models
uv run python -m flow.evaluation.demo
```

- Add or change a package: `uv add NAME` (or edit `pyproject.toml`), then commit `pyproject.toml` and `uv.lock`.
- uv keeps its environment in `.venv/` (ignored by git); delete the folder and run `uv sync` to rebuild it.
- The Jetson does not use uv: `flow/deploy/live.py` and `flow/deploy/trt_run.py` run there with the system `python3` of JetPack
  (numpy and `tensorrt` only).
- The GPU machines used for training have their own environment (`tracker/MACHINE_CHANGES.md`).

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
flow/deploy/build_jetson.sh              # flow/deploy/ -> ~/flow_live; builds trk_flow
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

Details, sanitizer builds and options: `capture/README.md`, `tracker/README.md`, `flow/README.md`.

Changes made on the machines (Jetson, GPU machine) are listed in `tracker/MACHINE_CHANGES.md`.

`capture/` cites `rs_investigation/` (measurements of the cameras on the Jetson that its design is based on, and the
`cpuload` tool its acceptance tests run from `~/rs_investigation` on the Jetson). That folder was removed from `main`
on 2026-12-07 and is on the branch `archive/with-rs-investigation`.

What runs on the Jetson: `capture/`, `tracker/`, `flow/deploy/`, `models/` and the engines built by `flow/export/`.
Everything else (`flow/datagen`, `flow/training`, `flow/evaluation`, `viewer/`, the tools) runs on a workstation.
Generated data, checkpoints and logs are never in git (`flow/data/`, `flow/runs/`, `tracker/logs/`,
`capture/test_logs/`, `viewer/demo_logs/`).

Branches: `main` is the deployed state. `archive/pre-cleanup` is `main` before experiment scripts, animations and
presentation figures were removed (2026-12-06). `archive/with-test-logs` is `main` before the staged layout of `flow/`, with the test logs that the test reports
cite. `experiment/riemannian-beckmann-transport` holds the one-step
pose-stage experiments; their results are negative and nothing from them is in `main`.
