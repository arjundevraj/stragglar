# torchtitan configs for the paper's runs: 8-way DDP (replicate), fp32 gradients, full activation
# checkpointing, 8k context, torchtitan's bundled c4_test data and test tokenizer (no downloads).
#   *_t4k: Table 2 (eval/run_e2e_eval.sh)     *_t8k: Fig. 3 (eval/run_motivation.sh)
# Inductor autotuning for flex_attention is off unless STRAGGLAR_AUTOTUNE=1.
import os as _os

from torchtitan.models.common.attention import FlexInnerAttention as _FlexAttn

if _os.environ.get("STRAGGLAR_AUTOTUNE", "0") != "1":
    _FlexAttn.inductor_configs = {
        **_FlexAttn.inductor_configs,
        "max_autotune": False,
        "coordinate_descent_tuning": False,
    }

from torchtitan.components.data import ConcatThenSplitPackingConfig, GrainDataLoader
from torchtitan.components.loss import ChunkedLossWrapper, CrossEntropyLoss
from torchtitan.components.metrics import MetricsProcessor
from torchtitan.components.optimizer import default_adamw, LRSchedulersContainer
from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
from torchtitan.distributed.activation_checkpoint import FullAC, SelectiveAC
from torchtitan.hf_datasets.text_datasets import DATASETS
from torchtitan.models.common.config_utils import decoder_vocab_size
from torchtitan.tools.profiler import Profiler
from torchtitan.trainer import Trainer


def _tp8_allreduce_config(
    registry,
    flavor: str,
    *,
    seq_len: int,
    tokens_per_rank: int,
    n_steps: int = 12,
    ac: str = "none",
    ep: int = 1,
) -> Trainer.Config:
    model_spec = registry(flavor, seq_len=seq_len)
    packed = ConcatThenSplitPackingConfig(dataset=DATASETS["c4_test"])
    ac_cfg = {
        "none": None,
        "selective": SelectiveAC.Config(),
        "full": FullAC.Config(),
    }[ac]
    return Trainer.Config(
        loss=ChunkedLossWrapper.Config(
            loss_fn=CrossEntropyLoss.Config(
                global_vocab_size=decoder_vocab_size(model_spec),
            ),
        ),
        hf_assets_path="./tests/assets/tokenizer",
        model_spec=model_spec,
        optimizer=default_adamw(lr=3e-4),
        lr_scheduler=LRSchedulersContainer.Config(warmup_steps=2),
        training=TrainingConfig(
            num_tokens_per_microbatch_per_dp_rank=tokens_per_rank,
            max_context_length=seq_len,
            steps=n_steps,
            disable_cuda_graphs=True,
        ),
        parallelism=ParallelismConfig(
            tensor_parallel_degree=8,
            enable_sequence_parallel=False,
            expert_parallel_degree=ep,
        ),
        compile=CompileConfig(enable=False),
        dataloader=GrainDataLoader.Config(dataset=packed, shuffle=False),
        metrics=MetricsProcessor.Config(log_freq=1, enable_tensorboard=False),
        activation_checkpoint=ac_cfg,
        profiler=Profiler.Config(enable_profiling=False, profile_freq=10),
    )


def _llama3_ddp8_fp32(tokens: int) -> Trainer.Config:
    from torchtitan.models.llama3 import model_registry

    cfg = _tp8_allreduce_config(
        model_registry, "8B", seq_len=8192, tokens_per_rank=tokens, ac="full"
    )
    cfg.parallelism = ParallelismConfig(
        data_parallel_replicate_degree=8,
        data_parallel_shard_degree=1,
        tensor_parallel_degree=1,
    )
    return cfg


def llama3_8b_ddp8_fp32_t8k():
    return _llama3_ddp8_fp32(8192)


def _tp8_generic(module: str, flavor: str, *, seq_len: int, tokens: int, ac: str = "full",
                 ep: int = 1, backend: str | None = None) -> Trainer.Config:
    import importlib
    m = importlib.import_module(f"torchtitan.models.{module}")
    reg = m.model_registry
    if backend is not None:
        reg = (lambda f, **kw: m.model_registry(f, attn_backend=backend, **kw))
    return _tp8_allreduce_config(reg, flavor, seq_len=seq_len, tokens_per_rank=tokens, ac=ac, ep=ep)


def llama3_8b_ddp8_fp32_t4k():
    return _llama3_ddp8_fp32(4096)


def _llama3_ddp8_fp32_flavor(flavor: str, tokens: int) -> Trainer.Config:
    from torchtitan.models.llama3 import model_registry

    cfg = _tp8_allreduce_config(
        model_registry, flavor, seq_len=8192, tokens_per_rank=tokens, ac="full"
    )
    cfg.parallelism = ParallelismConfig(
        data_parallel_replicate_degree=8,
        data_parallel_shard_degree=1,
        tensor_parallel_degree=1,
    )
    return cfg


def llama3_3b_ddp8_fp32_t4k():
    return _llama3_ddp8_fp32_flavor("3B", 4096)


def _ddp8_fp32_generic(model: str, flavor: str, tokens: int) -> Trainer.Config:
    cfg = _tp8_generic(model, flavor, seq_len=8192, tokens=tokens, ac="full")
    cfg.parallelism = ParallelismConfig(
        data_parallel_replicate_degree=8,
        data_parallel_shard_degree=1,
        tensor_parallel_degree=1,
    )
    return cfg


def qwen3_8b_ddp8_fp32_t4k():
    return _ddp8_fp32_generic("qwen3", "8B", 4096)


def qwen3_4b_ddp8_fp32_t4k():
    return _ddp8_fp32_generic("qwen3", "4B", 4096)


def qwen3_8b_ddp8_fp32_t8k():
    return _ddp8_fp32_generic("qwen3", "8B", 8192)


def llama3_3b_ddp8_fp32_t8k():
    return _llama3_ddp8_fp32_flavor("3B", 8192)


def qwen3_4b_ddp8_fp32_t8k():
    return _ddp8_fp32_generic("qwen3", "4B", 8192)
