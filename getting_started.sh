#!/bin/bash
# Kick-the-tires check, CPU only (no GPU, no CUDA).
# Needs python3 with requirements.txt installed and a C++17 compiler (c++/clang++/g++).
# Every step prints PASS or FAIL; outputs go to out/.
cd "$(dirname "$0")"
mkdir -p out
fail=0
step() {  # <name> <command...>
  local name=$1; shift
  printf '\n=== %s\n' "$name"
  if "$@" > "out/$name.log" 2>&1; then tail -n "${TAIL:-3}" "out/$name.log"; echo "PASS  $name"
  else tail -n 20 "out/$name.log"; echo "FAIL  $name   (full log: out/$name.log)"; fail=1; fi
}
step schedcheck_a100   bash tools/schedcheck/build.sh
SRC=code/lazy-h200 step schedcheck_h200 bash tools/schedcheck/build.sh
TAIL=16 step synthesizer  python3 tools/verify_schedule.py
step e2e_simulation    python3 paper_data/scripts/e2e_simulation.py --check
TAIL=12 step table2     python3 paper_data/scripts/table2.py
TAIL=1 step raw_data   python3 paper_data/scripts/check_raw.py
TAIL=1 step paper_claims python3 paper_data/scripts/check_claims.py
TAIL=1 step figures     bash paper_data/scripts/make_figures.sh
echo
[ $fail = 0 ] && echo "ALL CHECKS PASSED. Regenerated figures: out/figures/ (paper versions: paper_data/figures/)" \
              || echo "SOME CHECKS FAILED (see above)"
exit $fail
