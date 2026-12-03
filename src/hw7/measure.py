from __future__ import annotations

import asyncio
from collections.abc import Sequence
from threading import Event, Thread
from time import perf_counter
from typing import TYPE_CHECKING
from uuid import uuid4

import psutil

from .report import BatchMetrics, GenerationExample, RequestMetrics

if TYPE_CHECKING:
    from vllm import SamplingParams
    from vllm.v1.engine.async_llm import AsyncLLM


RSS_SAMPLE_INTERVAL_S = 0.05


def _process_tree_rss(process: psutil.Process) -> int:
    rss = process.memory_info().rss
    for child in process.children(recursive=True):
        try:
            rss += child.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return rss


async def _measure_request(
    engine: AsyncLLM,
    token_ids: Sequence[int],
    params: SamplingParams,
    request_id: str,
    started_at: float,
    generated_ids: list[int] | None = None,
) -> RequestMetrics:
    first_token_at = last_token_at = finished_at = None
    prompt_tokens = cached_tokens = None
    output_tokens = 0
    prompt = {"prompt_token_ids": list(token_ids)}

    async for chunk in engine.generate(prompt, params, request_id):
        now = perf_counter()
        if chunk.prompt_token_ids is not None:
            prompt_tokens = len(chunk.prompt_token_ids)
        if chunk.num_cached_tokens is not None:
            cached_tokens = chunk.num_cached_tokens
        new_tokens = sum(len(output.token_ids) for output in chunk.outputs)
        if new_tokens:
            if first_token_at is None:
                first_token_at = now
            last_token_at = now
            output_tokens += new_tokens
            if generated_ids is not None:
                for output in chunk.outputs:
                    generated_ids.extend(output.token_ids)
        if chunk.finished:
            finished_at = now

    if first_token_at is None or last_token_at is None or finished_at is None:
        raise RuntimeError(f"Incomplete token stream for {request_id}")
    if prompt_tokens != len(token_ids) or output_tokens != params.max_tokens:
        raise RuntimeError(
            f"{request_id}: expected {len(token_ids)}/{params.max_tokens} input/output tokens, "
            f"received {prompt_tokens}/{output_tokens}"
        )

    return RequestMetrics(
        ttft_s=first_token_at - started_at,
        tpot_s=(
            (last_token_at - first_token_at) / (output_tokens - 1)
            if output_tokens > 1
            else None
        ),
        latency_s=finished_at - started_at,
        output_tokens=output_tokens,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
    )


async def measure_batch(
    engine: AsyncLLM,
    *,
    token_ids: Sequence[int],
    output_tokens: int,
    concurrency: int,
    repeat: int,
    config: str,
    case: str,
    capture_example: bool = False,
) -> BatchMetrics:
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    if not token_ids or output_tokens < 1 or concurrency < 1:
        raise ValueError(
            "Positive input length, output length and concurrency required"
        )

    params = SamplingParams(
        temperature=0.0,
        ignore_eos=True,
        max_tokens=output_tokens,
        output_kind=RequestOutputKind.DELTA,
        detokenize=False,
    )
    process = psutil.Process()
    peak_rss = _process_tree_rss(process)
    stop_sampling = Event()

    def sample_rss() -> None:
        nonlocal peak_rss
        while not stop_sampling.wait(RSS_SAMPLE_INTERVAL_S):
            peak_rss = max(peak_rss, _process_tree_rss(process))

    batch_id = uuid4().hex
    generated_ids: list[int] | None = [] if capture_example else None
    sampler = Thread(target=sample_rss)
    sampler.start()
    try:
        async with asyncio.TaskGroup() as group:
            started_at = perf_counter()
            tasks = [
                group.create_task(
                    _measure_request(
                        engine,
                        token_ids,
                        params,
                        f"{batch_id}-{index}",
                        started_at,
                        generated_ids if index == 0 else None,
                    )
                )
                for index in range(concurrency)
            ]
    finally:
        stop_sampling.set()
        sampler.join()

    requests = tuple(task.result() for task in tasks)
    rss_bytes = max(peak_rss, _process_tree_rss(process))
    example = None
    if generated_ids is not None:
        tokenizer = engine.get_tokenizer()
        example = GenerationExample(
            prompt=tokenizer.decode(list(token_ids), skip_special_tokens=True),
            completion=tokenizer.decode(generated_ids, skip_special_tokens=True),
        )
    return BatchMetrics(
        config=config,
        case=case,
        input_tokens=len(token_ids),
        max_output_tokens=output_tokens,
        concurrency=concurrency,
        repeat=repeat,
        requests=requests,
        elapsed_s=max(request.latency_s for request in requests),
        rss_bytes=rss_bytes,
        example=example,
    )
