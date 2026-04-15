"""Run validity + quality metrics on generations.jsonl and write a report.

Usage:
    python run_eval.py --gen generations.jsonl --out report.json \
        [--save-renders renders/] [--no-clip]
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from metrics import ClipScorer, check_validity, compute_quality


def _safe_mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return mean(xs) if xs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", default="generations.jsonl")
    ap.add_argument("--out", default="report.json")
    ap.add_argument("--save-renders", default=None, help="dir to save PNGs")
    ap.add_argument("--no-clip", action="store_true")
    ap.add_argument("--clip-model", default="ViT-B-32")
    ap.add_argument("--clip-pretrained", default="openai")
    args = ap.parse_args()

    clip = None
    if not args.no_clip:
        try:
            clip = ClipScorer(args.clip_model, args.clip_pretrained)
        except Exception as e:
            print(f"[warn] CLIP unavailable ({e}); continuing without clip_score")

    render_dir = Path(args.save_renders) if args.save_renders else None
    if render_dir:
        render_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(args.gen) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    per_row = []
    by_cat: dict[str, list[dict]] = defaultdict(list)
    err_stages = Counter()

    for r in rows:
        validity, png = check_validity(r.get("svg"))
        quality = compute_quality(r["prompt"], png, clip) if (png and validity.nonempty) else None

        if validity.error_stage:
            err_stages[validity.error_stage] += 1

        if render_dir and png:
            out_path = render_dir / f"{r['id']}_s{r.get('sample_idx', 0)}.png"
            out_path.write_bytes(png)

        row = {
            "id": r["id"],
            "prompt": r["prompt"],
            "category": r.get("category", ""),
            "sample_idx": r.get("sample_idx", 0),
            "n_tokens": r.get("n_tokens"),
            "finish_reason": r.get("finish_reason"),
            "validity": validity.as_dict(),
            "quality": quality.as_dict() if quality else None,
        }
        per_row.append(row)
        by_cat[row["category"]].append(row)

    # Aggregate
    def agg(rs: list[dict]) -> dict:
        n = len(rs)
        if n == 0:
            return {"n": 0}
        v = [r["validity"] for r in rs]
        q = [r["quality"] for r in rs if r["quality"] is not None]
        return {
            "n": n,
            "extracted_rate":  mean(x["extracted"]  for x in v),
            "xml_parse_rate":  mean(x["xml_parse"]  for x in v),
            "svg_root_rate":   mean(x["svg_root"]   for x in v),
            "rasterize_rate":  mean(x["rasterizes"] for x in v),
            "nonempty_rate":   mean(x["nonempty"]   for x in v),
            "avg_element_count": mean(x["element_count"] for x in v),
            "avg_unique_tags":   mean(x["unique_tags"]   for x in v),
            "avg_clip_score":       _safe_mean([x["clip_score"]        for x in q]),
            "avg_nonbg_pixel_ratio": _safe_mean([x["nonbg_pixel_ratio"] for x in q]),
        }

    report = {
        "overall": agg(per_row),
        "by_category": {k: agg(v) for k, v in by_cat.items()},
        "error_stage_counts": dict(err_stages),
        "rows": per_row,
    }

    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # Console summary
    o = report["overall"]
    print(f"\n=== Overall (n={o['n']}) ===")
    print(f"  extracted  : {o['extracted_rate']:.1%}")
    print(f"  xml_parse  : {o['xml_parse_rate']:.1%}")
    print(f"  svg_root   : {o['svg_root_rate']:.1%}")
    print(f"  rasterizes : {o['rasterize_rate']:.1%}")
    print(f"  nonempty   : {o['nonempty_rate']:.1%}")
    if o["avg_clip_score"] is not None:
        print(f"  clip_score : {o['avg_clip_score']:.2f}")
    print(f"  nonbg_px   : {o['avg_nonbg_pixel_ratio']}")
    print(f"\nError stages: {dict(err_stages)}")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
