# ICP kernel: what each optimisation gives

2026-12-07, state of the code 2026-12-08. Measured on the Jetson Orin (6 cores, GCC 11.4, `-mcpu=cortex-a78ae`). The options are described in
[DESIGN.md](DESIGN.md) section 15; this is the account of what they are worth.

## Result

With the options that do not change the result, one ICP call costs about a quarter of what it did:

| | Code before | Exact options | The same + fast path / schedule |
|---|---|---|---|
| Hint trial, per ICP call | 2238 µs | 594 µs (3.8x) | 237 µs (9.5x) |
| Search ICP, per call | 3707 µs | 674 µs (5.5x) | |
| Track ICP, per call | 923 µs | 301 µs (3.1x) | 195 µs (4.8x) |
| Solver stage of a hint cycle, median | 1.59 ms | 0.63 ms | 0.30 ms |
| One search round | 259 ms | 56 ms | |
| Solver stage of a track cycle, median | 0.94 ms | 0.31 ms | 0.21 ms |

"Exact options" are the rewritten exact table, reuse between distance stages, the hand-written NEON kernel and the
scene index. They give the same verdict on every one of the 800 evaluation scenes and the same valid cycles and
errors on the track sequences; poses agree to rounding (1e-15). The last column adds the two options that shorten
the distance schedule; they are faster and not the same (below).

State of the code (2026-12-08):

- **Switched on in `config/tracker.json`:** `icp.correspondence_search: table_exact`, `icp.reuse_between_stages`,
  `icp.simd`, `cloud.scene_index`: the exact options.
- **Available, off:**
  - `icp.list_coordinates`: 4 % on hint trials, nothing in track state, 5.7 MB of memory.
  - `icp.schedule: by_state`: to be checked on the real camera first. It changed no cycle's validity on the
    synthetic sequences and the error went down slightly (0.193 mm against 0.202).
  - `hints.fast_path`: not with `hints.accept: best` (see "The fast path" below).
  - `hints.accept: first`, `hints.early_stop`.
- **Taken out of the code again** after the measurements below: the certified correspondence cache, Anderson
  acceleration, the gathered sums, the sorted points, the folded back-projection of the cloud builder. Their
  sections stay as the record; the code is in commit `8ebcf11`.

## How it was measured

- **Baseline:** the tracker of commit `c0b0972`, built beside the new code on the same machine.
- **Hint trials:** 800 of the 1,600 evaluation scenes (every second) with the hints of the deployed network. A
  trial runs the full three-stage ICP (50 / 20 / 10 mm) from the hint: 14.2 iterations and 17.2 correspondence
  passes on 400 points.
- **Search:** 50 scenes, one whole search round each, without time slicing: 16.9 iterations per ICP.
- **Track:** 24 synthetic sequences of 90 cycles (0.05 to 0.5 m/s, 20 to 150 deg/s, 1 mm noise), 800 points: 3.8
  iterations and 6.8 passes per cycle.
- **Time:** inside the ICP call, counted per kind of call, mean of three runs. Run-to-run spread of a variant is
  about 2 %, so differences below that are not findings.
- **Result check:** for hints, the verdict per scene (correct / wrong / none against the ground truth) and the pose;
  for track, valid cycles and pose error.

Files: `flow/runs/icpopt/jetson/` (all options, scalar), `jetson_simd/` (NEON against scalar), `jetson_layout/`
and `jetson_layout2/` (data layout). The runs were made hours apart; a row is compared with the reference of its own run.
`flow/runs/` is not tracked; the table of each run is kept in `flow/archive/results/icpopt/`.

## Each option

The cache and Anderson acceleration were removed from the code after this measurement (commit `8ebcf11` has them).

Microseconds per ICP call; the factor is against the row named in the "Against" column. The low-level and NEON rows
are from the later run, where the plain table measured 872 / 881 / 476.

| Option | Hint trial | Search | Track | Against | Result |
|---|---|---|---|---|---|
| KD-tree, the port | 2238 | 3707 | 923 | | |
| Reuse between stages | 2038 (1.10) | 3564 (1.04) | 711 (1.30) | KD-tree | identical |
| Certified cache | 2102 (1.06) | 3690 (1.00) | 627 (1.47) | KD-tree | identical |
| Exact table, rewritten | 860 (2.60) | 859 (4.32) | 448 (2.06) | KD-tree | identical |
| Table + reuse | 802 (1.07) | | 386 (1.16) | table | identical |
| Table + cache | 1216 (0.71) | | 395 (1.13) | table | identical |
| Table + low level (scalar) | 821 (1.06) | | 448 (1.06) | table | identical verdicts |
| Table + NEON | 637 (1.37) | 693 (1.27) | 370 (1.29) | table | identical verdicts |
| Fast path for hints | 782 (2.86) | | | KD-tree | 701 correct / 28 wrong (702 / 23) |
| Schedule by state | | | 432 (2.14) | KD-tree | same valid cycles |
| Anderson acceleration | 2360 (0.95) | | 920 (1.00) | KD-tree | 698 correct / 24 wrong |
| First passing hint, early stop | | | | | 710 correct / 15 wrong |
| Scene index | no measurable change | | | | identical |

1. **The table is most of the gain.** Per cell it now lists only the model points that can be the closest somewhere
   in the cell: 3.3 points on average, and 0.03 % of the cells fall back to the tree (before: 31 %). It takes 2.4 MB
   where the old table took 25 MB. The cell size is the spacing of the model's points, so nothing is tuned to one
   object.
2. **Reuse between stages** saves the first pass of the second and third stage. That is 12 % of the searches of a
   hint trial and 30 % in track state, where a call has few iterations per stage.
3. **The cache pays only with the tree.** In track state 53 % of the queries need no search. With the table a
   query costs about what the check costs, and the certificate needs the longer lists (17.6 MB), so it is slower.
4. **NEON** gives 22 % on a hint trial and 17 % on a track call over the scalar low-level code. Most of it comes
   from the table scan (two list entries per step, the cell and the list fetched ahead), not from the arithmetic
   of the 6x6 system. With the tree it gives 1 to 5 %: the time is in the tree.
5. **Fast path and schedule** cut the iterations from 14.2 to 4.5 (hints) and from 3.8 to 1.7 (track) by starting
   at the last stage that already has enough points in range. For hints this changes the verdict in 18 of 800
   scenes, on balance one correct pose fewer and five wrong ones more (next section).
6. **Anderson acceleration does not pay** (Zhang, Yao, Deng 2020). Point-to-plane steps converge in a few
   iterations per stage; most accelerated steps are worse than the plain one, and the rest save less than the
   rejected ones cost. The paper's gains are measured on point-to-point ICP.
7. **Order of the hints.** Accepting the first passing hint in rank order is better than the best passing one on
   this set (710 / 15 against 702 / 23). Ending the trials behind it saves little here: 84 % of the scenes have one
   hint.
8. **The scene index** does not show: the start positions are under 1 % of a search round, and below 6 hints
   building it costs more than the scans it replaces (it is not used there).

## The fast path: the 18 scenes

Scene by scene (`table` against `table+fastpath` in `flow/runs/icpopt/jetson/`):

| Verdict, full schedule -> fast path | Scenes | What happens |
|---|---|---|
| none -> correct | 6 | one hint each (one scene: two); the coarse stages had pulled a good hint away |
| wrong -> correct | 1 | |
| wrong -> none | 2 | wrong poses 155 and 298 mm off are no longer accepted |
| correct -> none | 1 | |
| correct -> wrong, by 7 to 8 mm | 2 | one hint; the local refinement ends just outside the 10 mm / 10 degree limit |
| correct -> wrong, by 147 to 442 mm | 5 | two hints |
| none -> wrong, by 323 mm | 1 | two hints |

The damage is the last two rows, and they have one cause. All six scenes have two hints, and the second one is far
from the object. With the full schedule its trial starts at 50 mm, moves, and ends with a fit that fails or scores
below the right hint. With the fast path it has 60 % of its points within 10 mm of the model where it stands, is
only refined there, passes the fit check with an inlier ratio of 0.60 to 0.85, and "best passing" picks it over
the right hint (per-hint scores were not recorded, so by how much is not known). In 4 of these 6 scenes accepting the first passing hint in rank order gives the right
pose with the full schedule. Whether `hints.fast_path` together with `hints.accept: first` keeps the gains without
these six has not been measured: the Jetson was not reachable when this was written.

## Data layout (structure of arrays)

Gathered sums and sorted points were removed from the code after this measurement; coordinates in the lists stay as
`icp.list_coordinates`.

Four experiments on top of the NEON kernel. Reference in the same run: table + NEON, 650 µs per hint trial, 702 µs
per search ICP, 376 µs per track call.

| Experiment | Hint trial | Search | Track | Result | Verdict |
|---|---|---|---|---|---|
| Coordinates in the table's lists (`icp.list_coordinates`) | 612 (1.06) | 674 (1.04) | 367 (1.03) | bit for bit | small gain, 8.1 MB instead of 2.4 MB |
| Correspondences gathered, two per step (`icp.gather`) | 625 (1.04) | | 370 (1.02) | rounding (6e-16) | within the spread in track |
| Points along a Z-order curve (`icp.sort_points`) | 640 (1.02) | | 376 (1.00) | rounding | a loss: the cycle gets slower |
| All three | 614 (1.06) | 676 (1.04) | 360 (1.04) | rounding | no better than the first alone |
| Scene points as three arrays | not built into the kernel | | | | about 2 % available |

- **Coordinates in the lists** remove the jump from the list to the model's point array. The gain is 3 to 6 %
  because the lists are short (3.3 entries), so the scan was already one or two cache lines. The table grows by a
  factor of 3.4, which is the concern raised beforehand; it stays far below the old table.
- **Gathering** makes the accumulation a clean two-wide loop, but the accumulation is a small part of a pass, and
  the copy into the buffers costs part of what it saves.
- **Sorting** makes consecutive queries fall into neighbouring cells, and the ICP call itself gets 1.5 % faster for
  hints. The sort costs more than that outside the call: the solver stage median goes from 0.688 to 0.709 ms (hints)
  and from 0.384 to 0.404 ms (track). The points come in image order, which is already nearly local.
- **Three arrays for the scene points** were measured alone (`tools/bench_transform_layout.cpp` in commit `8ebcf11`): the transform
  takes 2.4 ns per point instead of 5.3 ns, because nothing has to be shuffled between lanes. In a hint trial that
  is about 16 µs of 640. Converting the kernel means changing the point type through the workspace, the searches
  and the callers; it was not done for 2 %.

On top of the full exact set (`jetson_layout2/`; reference 595 µs per hint trial, 299 µs per track call):
coordinates in the lists give 573 µs for hints (4 %) and 306 µs in track state (no gain); adding the gathered
sums gives 575 and 303. So of the four, only the coordinates are worth anything, and only for hint trials.

## Cloud builder: backprojection folded into the rig transform

Removed from the code after this measurement (commit `8ebcf11` has it, with `trk_cloud_bench` and its test).

`cloud.fold_backprojection`, outside the ICP. The builder computed a camera-frame point per pixel (two divisions by
the focal lengths) and then `R * p + t`. The point is also `t + z * ray(u, v)`, and the ray `R * K^-1 * (u, v, 1)` is
linear in `u` and `v`: one base per row, then 6 multiplications and 6 additions per point, no division
(`core/cloud_points.hpp`).

The loop alone (`trk_cloud_bench`, the function the core calls, fastest of 9 rounds, nanoseconds per point):

| Image | Rectangle | Points per pair | Pixels with a point | Plain | Divisions as multiplications | Folded |
|---|---|---|---|---|---|---|
| Every pixel valid | track | 3768 | 100 % | 9.3 | 9.1 (1.02) | 3.9 (2.36) |
| Every pixel valid | search | 50880 | 100 % | 10.5 | 10.1 (1.05) | 4.5 (2.33) |
| Object and background plane | track | 3155 | 84 % | 9.6 | 9.5 (1.02) | 4.3 (2.22) |
| Object and background plane | search | 34876 | 69 % | 11.7 | 11.0 (1.07) | 5.7 (2.04) |
| Object only | track | 651 | 17 % | 15.1 | 14.9 (1.01) | 11.9 (1.27) |
| Object only | search | 683 | 1.3 % | 147 | 145 (1.01) | 145 (1.01) |

In the track cycle (`trk_track_bench`, 2160 cycles, five runs of each, exact table):

| | Plain | Folded |
|---|---|---|
| Cloud builder, mean of a run | 16.3 µs (16.0 to 17.0) | 13.9 µs (13.7 to 14.4) |
| Cloud builder, 99th percentile | 21.3 µs | 17.5 µs |
| Whole cycle, median | 565 µs (558 to 578) | 563 µs (556 to 572) |
| Valid cycles, error | 2152, 0.202 mm | 2152, 0.202 mm |

- **The arithmetic gets 2.0 to 2.4 times faster** where most pixels give a point. The divisions are not what was
  expensive: replacing them alone gives 1 to 7 %. The gain is the shorter chain of operations per point.
- **Where few pixels give a point there is nothing to gain:** the time goes into skipping pixels (object only in
  the search rectangle: 1.3 % of the pixels visited).
- **In the cycle it is 2.4 µs of 565** (15 % of the cloud builder, 0.4 % of the cycle), which is below the spread
  of the cycle time between runs. A search cycle over a full scene would save about 0.2 ms of its 8 ms slice.
- **Result:** the same pixels are taken (the depth test is unchanged), coordinates differ by at most 2.2e-16 m, and
  verdicts, point counts and errors of the track sequences are the same.
- **One case gets slower:** the whole image at every pixel with 1.3 % valid, 58 -> 90 ns per point (0.65). The
  tracker does not read such a rectangle (the search step is 4), and the cause was not looked for.
- So: harmless, and worth turning on only together with something that makes the builder matter, such as more
  points per camera.

Files: `flow/runs/icpopt/jetson_fold/`. Unit tests: `tests/test_cloud_points.cpp` (in commit `8ebcf11`).

## Open points

- **Not re-measured after the removal.** The numbers above are of commit `8ebcf11`. The kept paths are the same
  code; the unit tests pass, the Jetson timing was not repeated (not reachable on 2026-12-08).
- **Fast path with rank-order acceptance:** not measured (above).
- **Real camera:** every timing and every result check here is on recorded or synthetic scenes; `icp.schedule:
  by_state` waits for it.
- **x86:** `icp.simd` is NEON only; elsewhere it runs the scalar low-level code. CI runs the tests on both.

Closed on 2026-12-08: the early stop of hint trials runs under the thread sanitizer in CI; the returned 6x6 system
and the inlier flags after hint trials were corrected (DESIGN.md section 15); the "degenerate normal equations"
suspected on reading are not a defect (the factorization returns a finite step without anything along the free
directions, and the eigenvalue test of the fit check rejects the result: test `synth_degenerate_single_face_rejected`).

## Reproduce

```
tracker/tools/bench_icp_jetson.sh            # builds both trees on the Jetson, runs everything, about 50 minutes
ONLY='^table(\+simd.*)?$' tools/icp_bench_run.sh build-new OUT scenes.bin cpp_hints.bin    # a subset, on the Jetson
python3 tools/icp_bench_table.py OUT
```

The variants of the removed options are no longer in the scripts.

Unit tests: `tests/test_icp_options.cpp` (the exact options are compared bit for bit, the others to rounding and by
iteration count and inliers).
