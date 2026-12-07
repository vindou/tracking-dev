#!/bin/bash
# TensorRT engines of the inference process on the Jetson, from ONNX graphs (ssh jetson; trtexec of JetPack):
#   flow/deploy/build_engines.sh start NAME [DIR]   copy the graphs of DIR to ~/flow_probe/NAME, build the float16
#                                                   engines and time them (detached, about 20 min)
#   flow/deploy/build_engines.sh fetch NAME         print deploy.tsv (graph, median ms of three runs) once it is done
# DIR: a folder of graphs; default flow/deploy/graphs, the deployed graphs kept in git (Git LFS). A new export
# (python -m flow.export.graphs --deploy --act tanh_gelu --out DIR, on the dev branch) is another DIR.
# trk_flow --engines ~/flow_probe/NAME then runs them.
set -e
cd "$(dirname "$0")/../.."
cmd=$1; n=$2; DIR=${3:-flow/deploy/graphs}
[ -n "$n" ] || { echo "usage: $0 start|fetch NAME [DIR]"; exit 1; }
if [ "$cmd" = start ]; then
  head -c 20 "$DIR/stage1e.onnx" | grep -q "git-lfs" && { echo "$DIR holds Git LFS pointers: run git lfs pull first"; exit 1; }
  ssh jetson "mkdir -p ~/flow_probe/$n"
  rsync -a "$DIR"/ jetson:flow_probe/$n/
else
  ssh jetson "cd ~/flow_probe/$n && ls deploy.done > /dev/null && cat deploy.tsv"
fi
[ "$cmd" = start ] || exit 0
set -- "$n"
ssh -f jetson "setsid nohup bash -s $* > ~/flow_probe/deploy.out 2>&1 < /dev/null <<'REMOTE' &
TRT=/usr/src/tensorrt/bin/trtexec
for n in \"\$@\"; do
  cd ~/flow_probe/\$n; rm -f deploy.done deploy.tsv
  for g in stage1e stage2e stage2e1 refine refine1 score score1; do
    [ -f \$g.fp16.engine ] || \$TRT --onnx=\$g.onnx --fp16 --saveEngine=\$g.fp16.engine --skipInference > build_\$g.log 2>&1 || echo \"BUILD FAILED \$g\" >> deploy.tsv
  done
  for g in stage1e stage2e stage2e1 refine refine1 score score1; do
    m=\"\"
    for r in 1 2 3; do m=\"\$m \$(\$TRT --loadEngine=\$g.fp16.engine --duration=3 --useSpinWait 2>&1 | grep '\\] GPU Compute Time' | sed 's/.*median = \\([0-9.]*\\) ms.*/\\1/')\"; done
    echo \"\$g \$(echo \$m | tr ' ' '\\n' | sort -n | sed -n 2p)\" >> deploy.tsv
  done
  touch deploy.done
done
REMOTE"
echo started
