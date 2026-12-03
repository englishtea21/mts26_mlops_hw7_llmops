from __future__ import annotations

import argparse
import asyncio
import os
import platform
import subprocess
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .report import BatchMetrics, write_report
from .workload import CASES, ENABLE_THINKING, PROMPT_BLOCK, WARMUP_TOKENS, build_prompts

if TYPE_CHECKING:
    from vllm.v1.engine.async_llm import AsyncLLM


DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
ENGINE_OPTIONS = {
    "dtype": "float16",
    "kv_cache_dtype": "auto",
    "kv_cache_memory_bytes": 768 * 2**20,
    "max_model_len": 4096,
    "max_num_batched_tokens": 4096,
    "max_num_seqs": 3,
    "enable_prefix_caching": True,
    "disable_log_stats": True,
    "generation_config": "vllm",
    "seed": 0,
}


@dataclass(frozen=True)
class Config:
    weight_quant: str
    kv_cache_format: Literal["fp16", "q8_0"]

    @property
    def name(self) -> str:
        return f"weights_{self.weight_quant.lower()}__kv_{self.kv_cache_format}"

    @property
    def additional_config(self) -> dict[str, bool | str]:
        if self.kv_cache_format == "fp16":
            return {"turboquant": False}
        return {
            "turboquant": True,
            "k_quant": self.kv_cache_format,
            "v_quant": self.kv_cache_format,
        }


DEFAULT_CONFIGS = (
    Config(weight_quant="Q8_0", kv_cache_format="fp16"),
    Config(weight_quant="Q8_0", kv_cache_format="q8_0"),
)
BONUS_CONFIG = Config(weight_quant="Q4_K_M", kv_cache_format="fp16")


async def run_grid(
    engine: AsyncLLM, config: Config, repeats: int
) -> list[BatchMetrics]:
    from .measure import measure_batch

    prompts = build_prompts(engine.get_tokenizer())
    batches = []
    for case in CASES:
        print(f"{config.name} / {case.name} ({repeats})", flush=True)
        workload = {
            "token_ids": prompts[case.input_tokens],
            "concurrency": case.concurrency,
            "config": config.name,
        }
        await measure_batch(
            engine, **workload, output_tokens=WARMUP_TOKENS, repeat=0, case=case.name
        )
        for repeat in range(1, repeats + 1):
            if not await engine.reset_prefix_cache():
                raise RuntimeError("vLLM не очистил prefix cache")
            batch = await measure_batch(
                engine,
                **workload,
                output_tokens=case.output_tokens,
                repeat=repeat,
                case=case.name,
                capture_example=repeat == 1,
            )
            batches.append(batch)
            if case.name == "long_input" and repeat == 1:
                for warm_repeat in range(2, repeats + 1):
                    batch = await measure_batch(
                        engine,
                        **workload,
                        output_tokens=case.output_tokens,
                        repeat=warm_repeat,
                        case="long_cache",
                    )
                    batches.append(batch)
    return batches


def _sysctl(key: str) -> str | None:
    result = subprocess.run(
        ["/usr/sbin/sysctl", "-n", key], capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


async def run(
    model: str, configs: tuple[Config, ...], repeats: int, out_dir: Path
) -> None:
    import mlx.core as mx
    from huggingface_hub import hf_hub_download
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.platforms import current_platform
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm_metal.config import reset_config
    from vllm_metal.platform import MetalPlatform

    if not isinstance(current_platform, MetalPlatform) or not mx.metal.is_available():
        raise RuntimeError("vLLM Metal и GPU Apple Silicon должны быть доступны")

    gguf_stem = model.replace("/", "_")
    gguf_repo = f"bartowski/{gguf_stem}-GGUF"
    model_paths = {
        quant: Path(hf_hub_download(gguf_repo, filename=f"{gguf_stem}-{quant}.gguf"))
        for quant in dict.fromkeys(config.weight_quant for config in configs)
    }
    batches = []
    runs = {}
    for config in configs:
        model_path = model_paths[config.weight_quant]
        print(f"Загрузка {config.name} / {model_path.name}", flush=True)
        args = {
            **ENGINE_OPTIONS,
            "model": str(model_path),
            "tokenizer": model,
            "additional_config": config.additional_config,
        }
        # Metal хранит флаг TurboQuant в глобальной конфигурации процесса.
        reset_config()
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**args))
        try:
            batches.extend(await run_grid(engine, config, repeats))
            runs[config.name] = {
                "weight_quant": config.weight_quant,
                "kv_cache_format": config.kv_cache_format,
                "gguf_file": model_path.name,
                "gguf_revision": model_path.parent.name,
                "engine_args": args,
                "kv_block_size": engine.vllm_config.cache_config.block_size,
            }
        finally:
            engine.shutdown()

    write_report(
        out_dir,
        batches,
        {
            "model": model,
            "gguf_repo": gguf_repo,
            "hardware": {
                "chip": _sysctl("machdep.cpu.brand_string"),
                "machine": _sysctl("hw.model"),
                "unified_memory_bytes": (
                    int(memory) if (memory := _sysctl("hw.memsize")) else None
                ),
                "macos": platform.mac_ver()[0],
                "architecture": platform.machine(),
            },
            "versions": {name: version(name) for name in ("vllm", "vllm-metal", "mlx")},
            "python": platform.python_version(),
            "backend": os.environ["VLLM_METAL_BACKEND"],
            "device": os.environ["VLLM_MLX_DEVICE"],
            "temperature": 0,
            "ignore_eos": True,
            "enable_thinking": ENABLE_THINKING,
            "prompt_block": PROMPT_BLOCK,
            "warmup_output_tokens": WARMUP_TOKENS,
            "repeats": repeats,
            "configs": runs,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Бенчмарк GGUF на vLLM Metal")
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"имя модели на Hugging Face (по умолчанию {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("results"), help="новый каталог для отчёта"
    )
    parser.add_argument(
        "--repeats", type=int, default=3, help="число повторов, минимум 3"
    )
    parser.add_argument(
        "--bonus", action="store_true", help="добавить Q4_K_M с FP16 KV-кешем"
    )
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("--repeats должен быть ≥ 3")
    if args.out.exists():
        parser.error(f"каталог уже существует: {args.out}")
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("требуется macOS на Apple Silicon")

    os.environ["VLLM_METAL_BACKEND"] = "mlx"
    os.environ["VLLM_MLX_DEVICE"] = "gpu"
    model = args.model if "/" in args.model else f"Qwen/{args.model}"
    configs = DEFAULT_CONFIGS + (BONUS_CONFIG,) if args.bonus else DEFAULT_CONFIGS
    asyncio.run(run(model, configs, args.repeats, args.out))
    print(f"Отчёт: {args.out}")


if __name__ == "__main__":
    main()
