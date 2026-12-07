# flow/archive

Files that cannot be made again from the code and a seed, kept so that the figures in `docs/flow/README.md` stay
checkable. Nothing here is used by the deployed path or by any default of the code.

| folder | what | storage |
|---|---|---|
| `results/` | `results.json` of 107 evaluation runs through the tracker (per scene: verdicts and errors; per kind: the table), gzip. The file name is the run folder under `flow/data/` (`eval_e2_*`: runs on the 1,600 scenes of `eval2`). `flow.evaluation.compare` reads the unpacked file as `flow/data/NAME/results.json` | git |
| `results/icpopt/` | The tables of the ICP kernel benchmark on the Jetson Orin, 2026-12-07 (`docs/tracker/ICP_OPTIMISATION.md`): one text file per run as `tracker/tools/icp_bench_table.py` prints it, and the two logs of the cloud builder benchmark. The per-scene files they were made from are in `flow/runs/icpopt/` on the machine that ran them (not tracked) | git |
| `real_camera/` | the one test with the real cameras (2026-11-28 and 29, object on a shelf, no calibration file): mean depth per pixel of 180 pairs (`avg.bin`, `avg_now.bin`, pictures), one cloud (`cloud.csv`, picture), the poses of the tracker with and without hints (`poses_*.csv`). The 180 pairs themselves (257 MB) are only on the Jetson, `~/flow_probe/cam/` (`docs/MACHINE_CHANGES.md`) | Git LFS |
| `checkpoints/` | models that were trained and not adopted: `flow_relu.pt` (the deployed network retrained with ReLU, with its training log), `rnode_*.pt` (the RNODE experiment), `a.pt` with its log and `a_uniform_source.pt` (earlier flow models). The code that loads `a*.pt` and `rnode_*.pt` is not on this branch (`archive/pre-cleanup` and the commit named in "What was tried and left out") | Git LFS |

Not kept anywhere: the exports of the speed variants, the engine dumps, the logs of the live tests and the first
evaluation set (`flow/data/eval`); they were deleted on 2026-12-07. Their figures are in `docs/flow/README.md`, and
all of them can be produced again with the commands there (the live tests and dumps need the Jetson).
