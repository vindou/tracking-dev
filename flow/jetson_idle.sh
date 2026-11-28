#!/bin/bash
# Where the rest of the idle penalty comes from: with the GPU clock held at 1020 MHz, a proposal after a pause still
# takes longer than back to back. Every 16th scene of the evaluation set through trk_flow on the Jetson (scenes mode,
# --probe), one condition at a time, two repetitions in opposite order.
#   JETSON_SUDO=... flow/jetson_idle.sh run      about 30 min; the password is only passed on, not stored
#   flow/jetson_idle.sh table                    fetch to flow/runs/idle and print the table
# Conditions (pause after every scene in ms; everything else as the machine is set up):
#   back, gap100, gap300, gap700     pause 0 / 100 / 300 / 700
# and with the 700 ms pause, one thing at a time taken away from the idle machine:
#   gov        CPU governor "performance" (the cores stay at their highest clock)
#   cidle      the deep CPU idle state (c7) disabled
#   gov_cidle  both
#   gpupm      GPU runtime power management off (the GPU is not power-gated while idle)
#   emc        memory clock held at its highest rate
#   all        all four (what jetson_clocks does, without touching the fan)
# Second round (ROUND=2, folder idle2; pauses 10 / 20 / 50 / 100 ms, and with the 100 ms pause the GPU driver's own
# power saving, /sys/devices/platform/17000000.gpu):
#   elpg       engine power gating off (elpg_enable 0)        aelpg     its adaptive form off (aelpg_enable 0)
#   clockgate  clock gating off (elcg, blcg, slcg, flcg 0)    scaling   load-based scaling off (enable_3d_scaling 0)
#   gpuall     all of these
# Third round (ROUND=3, folder idle3): the keep-alive of trk_flow (--keepalive-ms K: a small engine run every K ms of the pause)
#   ka30_100, ka60_100, ka30_700   K = 30 / 60 ms with the 100 ms pause, K = 30 ms with the 700 ms pause; gap700 for comparison
# The settings are put back after every condition and at exit: schedutil, c7 enabled, GPU power "auto", memory clock free.
set -e
cd "$(dirname "$0")/.."
if [ "$1" = table ]; then
  N=idle${ROUND#1}; mkdir -p flow/runs/$N
  rsync -a jetson:flow_probe/$N/ flow/runs/$N/
  exec .venv/bin/python - $N <<'P'
import csv, glob, sys, numpy as np
from pathlib import Path
cat = np.load("flow/data/eval2/meta.npz")["cat"]
rows = {}
for f in sorted(glob.glob(f"flow/runs/{sys.argv[1]}/*_r[0-9].csv")):
    name, rep = Path(f).stem.rsplit("_r", 1)
    r = [x for x in csv.DictReader(open(f)) if str(cat[int(x["scene"])]) != "clean"][1:]      # four positions; without the first (warm-up)
    g = lambda k: np.array([float(x[k]) for x in r])
    parts = g("net1_ms") + g("net2_ms") + g("refine_ms") + g("score_ms")
    rows.setdefault(name, []).append([np.median(v) for v in (g("net_ms"), g("net1_ms"), g("net2_ms"), g("refine_ms"), g("score_ms"), g("net_ms") - parts,
                                                             g("prep_ms") + g("cloud_ms"), g("cpu_khz_before") / 1e3, g("gpu_hz_before") / 1e6)])
order = ["back", "gap10", "gap20", "gap50", "gap100", "gap300", "gap700", "gov", "cidle", "gov_cidle", "gpupm", "emc", "all", "elpg", "aelpg", "clockgate", "scaling", "gpuall", "ka30_100", "ka60_100", "ka30_700"]
base = np.mean(rows["back"], 0) if "back" in rows else None
print(f"{'condition':10s} networks ms per repetition | mean: position, pose, refinement, verifier, copies | cloud+prep | CPU MHz, GPU MHz before | networks - back to back")
for name in [n for n in order if n in rows] + sorted(set(rows) - set(order)):
    v = np.array(rows[name]); m = v.mean(0)
    print(f"{name:10s} " + " ".join(f"{x:6.1f}" for x in v[:, 0]) + f" | {m[1]:5.1f} {m[2]:5.1f} {m[3]:5.1f} {m[4]:5.1f} {m[5]:5.1f} | {m[6]:5.1f} | {m[7]:5.0f} {m[8]:5.0f} | "
          + (f"{m[0] - base[0]:+5.1f} (position {m[1] - base[1]:+.1f}, pose {m[2] - base[2]:+.1f}, refinement {m[3] - base[3]:+.1f}, verifier {m[4] - base[4]:+.1f}, copies {m[5] - base[5]:+.1f})" if base is not None else ""))
P
fi
[ -n "$JETSON_SUDO" ] || { echo "set JETSON_SUDO"; exit 2; }
ssh jetson "PW='$JETSON_SUDO' ENGINES=${ENGINES:-p2rf3} ROUND=${ROUND:-1} bash -s" <<'REMOTE'
D=~/flow_probe/idle${ROUND#1}; rm -rf $D; mkdir -p $D; G=/sys/devices/platform/17000000.gpu
gset() { root "echo $2 > $G/$1"; }
GP0="$(for f in elpg_enable aelpg_enable elcg_enable blcg_enable slcg_enable flcg_enable enable_3d_scaling; do echo $f=$(cat $G/$f); done)"
F=~/flow_live/build/trk_flow; E=/sys/kernel/debug/bpmp/debug/clk/emc
root() { echo "$PW" | sudo -S -p '' sh -c "$1"; }
gov() { root "for p in /sys/devices/system/cpu/cpufreq/policy*; do echo $1 > \$p/scaling_governor; done"; }
cidle() { root "for f in /sys/devices/system/cpu/cpu*/cpuidle/state1/disable; do echo $1 > \$f; done"; }
gpupm() { root "echo $1 > /sys/devices/platform/17000000.gpu/power/control"; }
emc() { if [ $1 = 1 ]; then root "echo 1 > $E/mrq_rate_locked; cat $E/max_rate > $E/rate"; else root "echo 0 > $E/mrq_rate_locked"; fi; }
restore() { gov schedutil; cidle 0; gpupm auto; emc 0; for kv in $GP0; do gset ${kv%=*} ${kv#*=}; done; }
trap restore EXIT
state() { echo "$1: governor $(cat /sys/devices/system/cpu/cpufreq/policy0/scaling_governor) c7-disabled $(cat /sys/devices/system/cpu/cpu0/cpuidle/state1/disable) gpu-power $(cat /sys/devices/platform/17000000.gpu/power/control) gpu-min $(cat /sys/class/devfreq/17000000.gpu/min_freq) emc $(root "cat $E/rate $E/mrq_rate_locked" | tr '\n' ' ') gpu $(for f in elpg_enable aelpg_enable elcg_enable blcg_enable slcg_enable flcg_enable enable_3d_scaling; do printf '%s' $(cat $G/$f); done)" >> $D/state.log; }
flow() {   # name, pause ms
  state $1
  $F --config ~/tracker/config/tracker.json --engines ~/flow_probe/$ENGINES --scenes ~/flow_probe/frozen/trt_eval/scenes.bin --step 16 --probe --gap-ms $2 $3 --out $D/$1.bin > $D/$1.log 2>&1
  mv $D/$1.bin.times.csv $D/$1.csv; rm -f $D/$1.bin; sleep 3
}
cond() {
  case $1 in
    back) flow back_r$2 0 ;;
    gap*) flow $1_r$2 ${1#gap} ;;
    ka*) k=${1#ka}; flow $1_r$2 ${k#*_} "--keepalive-ms ${k%_*}" ;;
    gov) gov performance; flow $1_r$2 700 ;;
    cidle) cidle 1; flow $1_r$2 700 ;;
    gov_cidle) gov performance; cidle 1; flow $1_r$2 700 ;;
    gpupm) gpupm on; flow $1_r$2 700 ;;
    emc) emc 1; flow $1_r$2 700 ;;
    all) gov performance; cidle 1; gpupm on; emc 1; flow $1_r$2 700 ;;
    elpg) gset elpg_enable 0; flow $1_r$2 100 ;;
    aelpg) gset aelpg_enable 0; flow $1_r$2 100 ;;
    clockgate) for f in elcg_enable blcg_enable slcg_enable flcg_enable; do gset $f 0; done; flow $1_r$2 100 ;;
    scaling) gset enable_3d_scaling 0; flow $1_r$2 100 ;;
    gpuall) for f in elpg_enable aelpg_enable elcg_enable blcg_enable slcg_enable flcg_enable enable_3d_scaling; do gset $f 0; done; flow $1_r$2 100 ;;
  esac
  restore
  echo "$1 r$2 $(date +%H:%M:%S)" >> $D/progress
}
L='back gap100 gap300 gap700 gov cidle gov_cidle gpupm emc all'
[ $ROUND = 2 ] && L='back gap10 gap20 gap50 gap100 elpg aelpg clockgate scaling gpuall'
[ $ROUND = 3 ] && L='back gap100 ka30_100 ka60_100 gap700 ka30_700'
for c in $L; do cond $c 1; done
for c in $(echo $L | tr ' ' '\n' | tac); do cond $c 2; done
touch $D/done
REMOTE
echo finished
