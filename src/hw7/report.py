from __future__ import annotations

import csv
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean, median, quantiles


@dataclass(frozen=True)
class RequestMetrics:
    ttft_s: float
    tpot_s: float | None
    latency_s: float
    output_tokens: int
    prompt_tokens: int
    cached_tokens: int | None = None

    @property
    def tokens_per_s(self) -> float:
        return self.output_tokens / self.latency_s


@dataclass(frozen=True)
class GenerationExample:
    prompt: str
    completion: str


@dataclass(frozen=True)
class BatchMetrics:
    config: str
    case: str
    input_tokens: int
    max_output_tokens: int
    concurrency: int
    repeat: int
    requests: tuple[RequestMetrics, ...]
    elapsed_s: float
    rss_bytes: int
    example: GenerationExample | None = None

    @property
    def throughput_tokens_per_s(self) -> float:
        return sum(request.output_tokens for request in self.requests) / self.elapsed_s


def _conditions(batch: BatchMetrics) -> dict:
    return {
        "config": batch.config,
        "case": batch.case,
        "input_tokens": batch.input_tokens,
        "max_output_tokens": batch.max_output_tokens,
        "concurrency": batch.concurrency,
    }


def _request_values(request: RequestMetrics) -> dict:
    return {
        "ttft_ms": request.ttft_s * 1_000,
        "tpot_ms": request.tpot_s * 1_000 if request.tpot_s is not None else None,
        "latency_ms": request.latency_s * 1_000,
        "output_tokens_per_s": request.tokens_per_s,
    }


def _batch_values(batch: BatchMetrics) -> dict:
    return {
        "batch_elapsed_ms": batch.elapsed_s * 1_000,
        "batch_throughput_tokens_per_s": batch.throughput_tokens_per_s,
        "peak_rss_mib": batch.rss_bytes / 2**20,
    }


def _average_and_median(rows: Sequence[dict]) -> dict:
    summary = {}
    for metric in rows[0]:
        values = [row[metric] for row in rows if row[metric] is not None]
        summary[f"{metric}_mean"] = fmean(values) if values else None
        summary[f"{metric}_median"] = median(values) if values else None
    return summary


def _summarize(batches: Sequence[BatchMetrics]) -> list[dict]:
    groups = defaultdict(list)
    for batch in batches:
        if batch.case == "long_cache":
            continue
        key = (
            batch.config,
            batch.case,
            batch.input_tokens,
            batch.max_output_tokens,
            batch.concurrency,
        )
        groups[key].append(batch)

    summary = []
    for group in groups.values():
        request_values = [
            _request_values(request) for batch in group for request in batch.requests
        ]
        batch_values = [_batch_values(batch) for batch in group]
        latencies = [row["latency_ms"] for row in request_values]
        concurrent = group[0].concurrency > 1
        latency_p95 = (
            quantiles(latencies, n=100, method="inclusive")[94] if concurrent else None
        )
        summary.append(
            {
                **_conditions(group[0]),
                "repeats": len(group),
                "requests": len(request_values),
                **_average_and_median(request_values),
                "latency_ms_p50": median(latencies) if concurrent else None,
                "latency_ms_p95": latency_p95,
                **_average_and_median(batch_values),
            }
        )
    return summary


def _write_csv(path: Path, rows: Sequence[dict], columns: Sequence[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def write_report(
    out_dir: Path,
    batches: Sequence[BatchMetrics],
    metadata: Mapping[str, object],
) -> None:
    if not batches:
        raise ValueError("Нет замеров для отчёта")

    request_rows = []
    batch_rows = []
    cache_rows = []
    generation_rows = []
    for batch in batches:
        conditions = {**_conditions(batch), "repeat": batch.repeat}
        batch_rows.append({**conditions, **_batch_values(batch)})
        if batch.example is not None:
            generation_rows.append(
                {
                    **conditions,
                    "request": 1,
                    "prompt": batch.example.prompt,
                    "completion": batch.example.completion,
                }
            )
        for index, request in enumerate(batch.requests, start=1):
            row = {
                **conditions,
                "request": index,
                "prompt_tokens": request.prompt_tokens,
                "output_tokens": request.output_tokens,
                "cached_tokens": request.cached_tokens,
                **_request_values(request),
            }
            request_rows.append(row)
            if batch.case == "long_input" and batch.repeat == 1:
                cache_rows.append({"phase": "cold", **row})
            elif batch.case == "long_cache":
                cache_rows.append({"phase": "warm", **row})

    summary = _summarize(batches)
    metadata_json = json.dumps(dict(metadata), indent=2, ensure_ascii=False)
    out_dir.mkdir(parents=True)
    _write_csv(out_dir / "requests.csv", request_rows, tuple(request_rows[0]))
    _write_csv(out_dir / "batches.csv", batch_rows, tuple(batch_rows[0]))
    _write_csv(out_dir / "summary.csv", summary, tuple(summary[0]))
    _write_csv(out_dir / "prefix_cache.csv", cache_rows, ("phase", *request_rows[0]))
    _write_csv(
        out_dir / "generations.csv",
        generation_rows,
        (
            *_conditions(batches[0]),
            "repeat",
            "request",
            "prompt",
            "completion",
        ),
    )
    (out_dir / "metadata.json").write_text(metadata_json + "\n", encoding="utf-8")
