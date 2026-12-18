"""The `mlx-vlm` runtime of `bench answer`, for a candidate `mlx-lm` cannot load (Gemma 4 12B is
`gemma4_unified`, docs/44 amendment of 2026-12-18). Text only, greedy, reasoning off: the chat template is rendered
with the family's "off" kwargs exactly as `mlx_backend` does, then `mlx_vlm.generate` decodes it.
`mlx_vlm` is imported inside `make_vlm_generate` only (the `vlm` dependency group)."""

import importlib.metadata
import time

from s1d1_bench.judge_runner import GenerateFn, GenerateResult
from s1d1_bench.mlx_backend import describe_model, parse_thinking


def make_vlm_generate(model_id: str, thinking: str, max_tokens: int = 4096) -> tuple[GenerateFn, dict]:
    if parse_thinking(thinking) is not None:
        raise ValueError("the mlx-vlm runtime of bench answer only runs with --thinking off")
    model_dir, family, meta = describe_model(model_id, thinking)
    try:
        from mlx_vlm import generate as vlm_generate
        from mlx_vlm import load
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError("the mlx-vlm runtime needs `uv run --group judge --group vlm ...`") from exc
    meta["mlx_lm_version"] = importlib.metadata.version("mlx-lm")
    meta["mlx_vlm_version"] = importlib.metadata.version("mlx-vlm")
    meta["runtime"] = "mlx-vlm"
    meta["behaviour"] += " Run with mlx-vlm (text only), not mlx-lm."
    model, processor = load(str(model_dir))
    tokenizer = getattr(processor, "tokenizer", processor)
    kwargs = family.template_kwargs(thinking)

    def generate(messages: list[dict]) -> GenerateResult:
        text = tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, **kwargs)
        text += family.off_prefill
        started = time.perf_counter()
        res = vlm_generate(model, processor, text, max_tokens=max_tokens, temperature=0.0, verbose=False)
        wall_s = round(time.perf_counter() - started, 3)
        finish = "length" if res.generation_tokens >= max_tokens else "stop"
        return GenerateResult(res.text, res.prompt_tokens, res.generation_tokens, finish, wall_s)

    return generate, meta
