# End-to-end training (Table 2, Fig. 3)

Needs one 8-GPU NVLink node (the paper used 8×H200; Fig. 3 also 8×A100).

| Path | Contents |
|---|---|
| `../implementation/torch_ext/` | PyTorch extension: CUDA executor and control plane |
| `stragglar_titan.py` | routes torchtitan's DDP AllReduce through the extension |
| `recipes/config_registry.py` | model configs |
| `straggler_study/sharegpt_lengths.json` | ShareGPT conversation lengths, used for per-rank token counts |
| `setup/` | environment setup and extension build with correctness tests |
| `eval/` | run scripts |

## Setup

The scripts expect the repository at `/workspace/straggler-allreduce`, torchtitan at `/workspace/torchtitan` and the
venv at `/workspace/venvs/tt`; `setup_h200_vm.sh` creates this on Ubuntu 24.04 with CUDA 13.0. The paper's software
versions are in `paper_data/e2e_training/environment_h200.json`.

```bash
sudo bash e2e/setup/setup_h200_vm.sh
bash e2e/setup/build_ext.sh implementation/torch_ext   # A100: STRAGGLAR_ARCH=sm_80
```

`build_ext.sh` runs the 8-GPU tests, which must print `CP_BYPASS_TEST PASS` and `ALL BF16/FP32 CASES PASS`.

## Run

```bash
cd /workspace/straggler-allreduce/e2e
bash eval/run_e2e_eval.sh                  # Table 2 runs
bash eval/collect_e2e_eval.sh              # prints Table 2 next to the paper's values
MACHINE=H200 bash eval/run_motivation.sh   # Fig. 3 (MACHINE=A100 for the A100 curves)
```
