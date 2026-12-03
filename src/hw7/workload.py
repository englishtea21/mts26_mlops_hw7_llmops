from collections.abc import Callable
from dataclasses import dataclass

SHORT_TOKENS = 100
LONG_TOKENS = 3500
WARMUP_TOKENS = 8

PROMPT_BLOCK = (
    "Explain the basics of quantum mechanics to a six-year-old. "
    "Use simple words and one familiar example. "
    "Explain how tiny particles can behave like waves. "
    "Keep your answer under 512 tokens and avoid equations.\n"
)


@dataclass(frozen=True)
class Case:
    name: str
    input_tokens: int = SHORT_TOKENS
    output_tokens: int = 128
    concurrency: int = 1


CASES = (
    Case("base"),
    Case("long_output", output_tokens=512),
    Case("parallel_2", concurrency=2),
    Case("parallel_3", concurrency=3),
    Case("long_input", input_tokens=LONG_TOKENS),
)


def build_prompts(encode: Callable[[str], list[int]]) -> dict[int, list[int]]:
    block = encode(PROMPT_BLOCK)
    long_prompt = (block * ((LONG_TOKENS + len(block) - 1) // len(block)))[:LONG_TOKENS]
    return {SHORT_TOKENS: long_prompt[:SHORT_TOKENS], LONG_TOKENS: long_prompt}
