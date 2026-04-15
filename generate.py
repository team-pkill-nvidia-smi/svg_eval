"""Batch SVG generation with vLLM."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from vllm import LLM, SamplingParams

SYSTEM = (
    "You are an expert SVG illustrator. Given a short description, output a "
    "single, complete, valid SVG document and nothing else. Use a viewBox of "
    "0 0 256 256. Do not include explanations or Markdown fences."
)

SVG_RE_FULL = re.compile(r"<svg\b[\s\S]*?</svg>", re.IGNORECASE)
SVG_RE_SELF = re.compile(r"<svg\b[^>]*/>", re.IGNORECASE)
FENCE_RE = re.compile(r"```(?:svg|xml)?\s*([\s\S]*?)```", re.IGNORECASE)


def build_prompts(tokenizer, items: list[dict]) -> list[str]:
    rendered = []
    for it in items:
        msgs = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Draw: {it['prompt']}"},
        ]
        rendered.append(
            tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        )
    return rendered


def extract_svg(text: str) -> str | None:
    """Find an SVG in model output. Handles markdown fences and self-closing tags."""
    if not text:
        return None
    # Try inside fenced code blocks first
    candidates = [m.group(1) for m in FENCE_RE.finditer(text)]
    candidates.append(text)
    for c in candidates:
        m = SVG_RE_FULL.search(c)
        if m:
            return m.group(0)
        m = SVG_RE_SELF.search(c)
        if m:
            return m.group(0)
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-3-270m-it")
    ap.add_argument("--prompts", default="prompts.json")
    ap.add_argument("--out", default="generations.jsonl")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--n", type=int, default=1, help="samples per prompt")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-model-len", type=int, default=4096)
    args = ap.parse_args()

    items = json.loads(Path(args.prompts).read_text())

    llm = LLM(
        model=args.model,
        dtype=args.dtype,
        max_model_len=args.max_model_len,
        enforce_eager=False,
    )
    tok = llm.get_tokenizer()
    rendered = build_prompts(tok, items)

    sp = SamplingParams(
        temperature=args.temperature,
        top_p=0.95,
        max_tokens=args.max_tokens,
        n=args.n,
        stop=["</svg>"],
        include_stop_str_in_output=True,
    )

    outputs = llm.generate(rendered, sp)

    with open(args.out, "w") as f:
        for item, out in zip(items, outputs):
            for i, comp in enumerate(out.outputs):
                raw = comp.text
                svg = extract_svg(raw)
                rec = {
                    "id": item["id"],
                    "prompt": item["prompt"],
                    "category": item.get("category", ""),
                    "sample_idx": i,
                    "raw": raw,
                    "svg": svg,
                    "finish_reason": comp.finish_reason,
                    "n_tokens": len(comp.token_ids),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
