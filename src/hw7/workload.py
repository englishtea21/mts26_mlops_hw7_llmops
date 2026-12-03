from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.tokenizers import TokenizerLike

SHORT_TOKENS = 100
LONG_TOKENS = 3500
WARMUP_TOKENS = 8
ENABLE_THINKING = False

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


def build_prompts(tokenizer: TokenizerLike) -> dict[int, list[int]]:
    marker = "__HW7_PROMPT__"
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": marker}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=ENABLE_THINKING,
    )
    assert isinstance(template, str)
    prefix_text, suffix_text = template.split(marker, maxsplit=1)
    prefix = tokenizer.encode(prefix_text, add_special_tokens=False)
    suffix = tokenizer.encode(suffix_text, add_special_tokens=False)
    template_tokens = len(prefix) + len(suffix)
    if template_tokens >= SHORT_TOKENS:
        raise ValueError("Шаблон чата не помещается в короткий вход")

    block = tokenizer.encode(PROMPT_BLOCK, add_special_tokens=False)
    body = block * ((LONG_TOKENS - template_tokens + len(block) - 1) // len(block))
    return {
        length: prefix + body[:length - template_tokens] + suffix
        for length in (SHORT_TOKENS, LONG_TOKENS)
    }
