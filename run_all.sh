#!/usr/bin/env bash
# Reproduce the numerical results and Figures 1-3 of the paper.
# Usage: bash run_all.sh            (all experiments, then figures)
#        bash run_all.sh figures    (figures only, from results/)
set -euo pipefail
cd "$(dirname "$0")/src"
mkdir -p ../results ../figures
if [ "${1:-all}" != "figures" ]; then
  python3 e1.py
  python3 e2.py
  python3 e3.py
  python3 e3b.py
  for cfg in orig_1e wide_4e; do python3 e4s.py "$cfg" 0.01,0.05 5; done
  for cfg in samelam_res_R2 samelam_above_R4 samelam_below_R04; do python3 e4s.py "$cfg" 0.01 5; done
  python3 agg_e4s.py | tee ../results/E4s_summary.txt
  python3 e4_fig_bp.py
  python3 e_eps.py
  python3 e_samelam_lin.py
  python3 e5.py
  (cd ../verification && python3 physical_parameters.py > ../results/physical_parameters.out)
fi
python3 figs_paper.py
echo "done: results/ and figures/"
