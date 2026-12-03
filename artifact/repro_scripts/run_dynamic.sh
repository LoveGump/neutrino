#!/usr/bin/env bash
# Sequentially run remaining dynamic sections (GPU is shared, so no parallelism).
# Usage: bash run_dynamic.sh [section ...]   sections: dmat_rerun kernel_overhead warp_sched max_mem exposed_latency
# conda activate/deactivate hooks reference unset vars, so enable -u only afterwards
source /cpfs01/projects-HDD/xuyuedong_HDD/xuyuedong/anaconda3/bin/activate fjq_neutrino
set -u
D=/cpfs01/projects-HDD/xuyuedong_HDD/xuyuedong/fjq/neutrino/artifact/dynamic
LOG=$D/logs
mkdir -p "$LOG"
SECTIONS=("$@")
[ ${#SECTIONS[@]} -eq 0 ] && SECTIONS=(dmat_rerun kernel_overhead warp_sched max_mem)

stamp() { echo "[$(date +%F' '%T)] $*"; }

for sec in "${SECTIONS[@]}"; do
  s=$(date +%s)
  stamp "START $sec (disk free: $(df -h "$D" | awk 'NR==2{print $4}'))"
  case $sec in
    dmat_rerun)
      for spec in fig1:attn fig10a:attn; do
        f=${spec%%:*}; k=${spec##*:}
        (cd "$D/dmat" && neutrino -p dmat -k "$k" --tracedir trace python "$f.py") \
          > "$LOG/dmat_$f.out" 2> "$LOG/dmat_$f.err"
        stamp "  dmat $f exit=$?"
      done ;;
    kernel_overhead)
      (cd "$D/kernel_overhead" && python main.py) > "$LOG/kernel_overhead.out" 2> "$LOG/kernel_overhead.err"
      stamp "  main.py exit=$?"
      (cd "$D/kernel_overhead" && python overhead.py) > "$LOG/kernel_overhead_result.txt" 2>&1
      stamp "  overhead.py exit=$?" ;;
    warp_sched)
      (cd "$D/warp_sched" && python main.py) > "$LOG/warp_sched.out" 2> "$LOG/warp_sched.err"
      stamp "  main.py exit=$?" ;;
    max_mem)
      (cd "$D" && python "$D/../repro_scripts/max_mem_collect.py") > "$LOG/max_mem.out" 2> "$LOG/max_mem.err"
      stamp "  collect exit=$?" ;;
    exposed_latency)
      (cd "$D/exposed_latency" && python "$D/../repro_scripts/exposed_latency_neutrino.py") > "$LOG/exposed_latency.out" 2> "$LOG/exposed_latency.err"
      stamp "  main.py exit=$?" ;;
    *) stamp "unknown section $sec" ;;
  esac
  stamp "END $sec took $(( $(date +%s) - s ))s"
done
