#!/bin/bash
# After run_e2e_eval.sh: copy the runs into paper_data/e2e_rerun and paper_data/control_plane_rerun (same layout as
# paper_data/e2e_training and paper_data/control_plane_latency), then print Table 2 and the control-plane latency.
set -e
R=/workspace/straggler-allreduce; E=$R/e2e/eval; T=/workspace/venvs/tt/bin/python
D=$R/paper_data/e2e_rerun; C=$R/paper_data/control_plane_rerun; rm -rf $D $C; mkdir -p $D $C
for m in llama3_8b qwen3_8b llama3_3b qwen3_4b; do
  mkdir -p $D/sl_bulk_$m $D/sl_ovl_$m
  cp -r $E/st_bulk_$m/ring.log $E/st_bulk_$m/ring.steplog $E/st_bulk_$m/stragglar.log $E/st_bulk_$m/stragglar.steplog $D/sl_bulk_$m/
  cp -r $E/st_ovl_$m/ring.log $E/st_ovl_$m/ring.steplog $E/st_ovl_$m/stragglar.log $E/st_ovl_$m/stragglar.steplog $E/st_ovl_$m/policy.txt $D/sl_ovl_$m/
done
for k in bulk ovl; do mkdir -p $C/cp_${k}_llama3_8b; cp -r $E/cp_st_${k}_llama3_8b/stragglar.log $E/cp_st_${k}_llama3_8b/stragglar.steplog $C/cp_${k}_llama3_8b/; done
cp $E/cp_st_ovl_llama3_8b/policy.txt $C/cp_ovl_llama3_8b/
$T - <<'PY'
import json
t = json.load(open("/workspace/straggler-allreduce/paper_data/e2e_training/thresholds.json"))
json.dump(t, open("/workspace/straggler-allreduce/paper_data/e2e_rerun/thresholds.json", "w"), indent=1)
PY
cd $R/paper_data/scripts
E2E_DIR=e2e_rerun CP_DIR=control_plane_rerun $T table2.py
