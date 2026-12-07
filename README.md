# tracking-dev

Pose tracking of one known object with two Intel RealSense D435i on a Jetson Orin Nano.

| folder | what | start with |
|---|---|---|
| `capture/` | camera capture process: synchronised depth pairs into a shared buffer | `capture/README.md` |
| `tracker/` | the tracker (C++): search, ICP, fit check, filter, logs, tools | `tracker/README.md` |
| `flow/` | learned pose proposals for the tracker in search state (flow matching, verifier), training, evaluation, the inference process on the Jetson | `flow/README.md` |
| `viewer/` | live viewer and demo script | `viewer/DEMO.md` |
| `models/`, `assets/` | the test object and rig: tracker models, CAD, camera transforms | |

Changes made on the machines (Jetson, GPU machine) are listed in `tracker/MACHINE_CHANGES.md`.

`capture/` cites `rs_investigation/` (measurements of the cameras on the Jetson that its design is based on, and the
`cpuload` tool its acceptance tests run from `~/rs_investigation` on the Jetson). That folder was removed from `main`
on 2026-12-07 and is on the branch `archive/with-rs-investigation`.

Branches: `main` is the deployed state. `archive/pre-cleanup` is `main` before experiment scripts, animations and
presentation figures were removed (2026-12-06). `experiment/riemannian-beckmann-transport` holds the one-step
pose-stage experiments; their results are negative and nothing from them is in `main`.
