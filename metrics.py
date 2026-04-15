"""SVG validity + rendered-image quality metrics.

Validity tiers (progressive, each implies the previous):
  1. extracted     — a <svg>...</svg> block was found in model output
  2. xml_parse     — parses as XML (lxml strict)
  3. svg_root      — root tag is <svg>
  4. rasterizes    — cairosvg renders it to a PNG without error
  5. nonempty      — rendered PNG is not entirely blank/transparent

Quality metrics (only computed when rasterizes == True):
  - clip_score          : cosine(text, image) * 100  (CLIP ViT-B/32)
  - element_count       : number of SVG elements (shape diversity proxy)
  - unique_tags         : count of distinct tag names
  - nonbg_pixel_ratio   : fraction of non-background pixels
"""
from __future__ import annotations

import io
from dataclasses import dataclass, asdict
from typing import Any

SVG_TAGS = {
    "path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
    "text", "g", "use", "defs", "linearGradient", "radialGradient", "stop",
    "clipPath", "mask", "pattern", "image", "symbol", "marker", "filter",
}


@dataclass
class ValidityReport:
    extracted: bool = False
    xml_parse: bool = False
    svg_root: bool = False
    rasterizes: bool = False
    nonempty: bool = False
    error_stage: str | None = None      # which stage failed
    error_msg: str | None = None        # short error text
    element_count: int = 0
    unique_tags: int = 0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _strip_namespace(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def check_validity(svg_text: str | None) -> tuple[ValidityReport, bytes | None]:
    """Run staged validity checks. Returns (report, rendered_png_bytes_or_None)."""
    rep = ValidityReport()
    if not svg_text:
        rep.error_stage = "extracted"
        rep.error_msg = "no <svg> block found in output"
        return rep, None
    rep.extracted = True

    # Stage 2: XML parse
    try:
        from lxml import etree
        parser = etree.XMLParser(resolve_entities=False, recover=False)
        root = etree.fromstring(svg_text.encode("utf-8"), parser=parser)
    except Exception as e:
        rep.error_stage = "xml_parse"
        rep.error_msg = _short(e)
        return rep, None
    rep.xml_parse = True

    # Stage 3: svg root
    if _strip_namespace(root.tag).lower() != "svg":
        rep.error_stage = "svg_root"
        rep.error_msg = f"root tag is <{root.tag}>, not <svg>"
        return rep, None
    rep.svg_root = True

    # Element stats
    tags = [_strip_namespace(el.tag) for el in root.iter() if isinstance(el.tag, str)]
    rep.element_count = len(tags)
    rep.unique_tags = len({t for t in tags if t in SVG_TAGS})

    # Stage 4: rasterize
    try:
        import cairosvg
        png = cairosvg.svg2png(
            bytestring=svg_text.encode("utf-8"),
            output_width=256,
            output_height=256,
        )
    except Exception as e:
        rep.error_stage = "rasterizes"
        rep.error_msg = _short(e)
        return rep, None
    rep.rasterizes = True

    # Stage 5: nonempty
    try:
        from PIL import Image
        import numpy as np
        img = Image.open(io.BytesIO(png)).convert("RGBA")
        arr = np.asarray(img)
        alpha = arr[..., 3]
        rgb = arr[..., :3]
        # "nonempty" if any pixel is not fully transparent AND not uniform color
        if alpha.max() == 0:
            rep.error_stage = "nonempty"
            rep.error_msg = "fully transparent"
            return rep, png
        visible = rgb[alpha > 0]
        if visible.size == 0 or (visible.max(0) == visible.min(0)).all():
            rep.error_stage = "nonempty"
            rep.error_msg = "uniform color"
            return rep, png
    except Exception as e:
        rep.error_stage = "nonempty"
        rep.error_msg = _short(e)
        return rep, png
    rep.nonempty = True
    return rep, png


def _short(e: Exception, n: int = 160) -> str:
    s = f"{type(e).__name__}: {e}"
    return s if len(s) <= n else s[: n - 3] + "..."


# ---------- Quality metrics ----------

@dataclass
class QualityReport:
    clip_score: float | None = None
    nonbg_pixel_ratio: float | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ClipScorer:
    """CLIPScore using open_clip ViT-B/32. Loaded lazily once."""

    def __init__(self, model_name: str = "ViT-B-32", pretrained: str = "openai", device: str | None = None):
        import torch
        import open_clip
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device).eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    def score(self, prompt: str, png_bytes: bytes) -> float:
        import io as _io
        from PIL import Image
        img = Image.open(_io.BytesIO(png_bytes)).convert("RGB")
        img_t = self.preprocess(img).unsqueeze(0).to(self.device)
        txt_t = self.tokenizer([prompt]).to(self.device)
        with self.torch.no_grad():
            img_f = self.model.encode_image(img_t)
            txt_f = self.model.encode_text(txt_t)
            img_f = img_f / img_f.norm(dim=-1, keepdim=True)
            txt_f = txt_f / txt_f.norm(dim=-1, keepdim=True)
            cos = (img_f * txt_f).sum(-1).item()
        # Standard CLIPScore scales cosine by 2.5 and clamps to [0, 100]; we report
        # plain cosine*100 for interpretability (values ~20–35 are typical).
        return max(0.0, cos) * 100.0


def nonbg_ratio(png_bytes: bytes, bg_tol: int = 8) -> float:
    """Fraction of pixels that differ from the dominant (likely background) color."""
    from PIL import Image
    import numpy as np
    img = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    arr = np.asarray(img)
    # Composite on white
    a = arr[..., 3:4] / 255.0
    rgb = (arr[..., :3] * a + 255 * (1 - a)).astype(np.uint8).reshape(-1, 3)
    # Find dominant quantized bucket, then take the mean of pixels in it as the
    # dominant color (quantized key * 16 loses up to 15/channel).
    q = (rgb // 16).astype(np.int32)
    keys = q[:, 0] * 65536 + q[:, 1] * 256 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    dom_mask = keys == vals[counts.argmax()]
    dom_rgb = rgb[dom_mask].mean(0)
    diff = np.abs(rgb.astype(np.int32) - dom_rgb).max(-1)
    return float((diff > bg_tol).mean())


def compute_quality(prompt: str, png_bytes: bytes, clip: ClipScorer | None) -> QualityReport:
    qr = QualityReport()
    try:
        qr.nonbg_pixel_ratio = nonbg_ratio(png_bytes)
    except Exception:
        qr.nonbg_pixel_ratio = None
    if clip is not None:
        try:
            qr.clip_score = clip.score(prompt, png_bytes)
        except Exception:
            qr.clip_score = None
    return qr
