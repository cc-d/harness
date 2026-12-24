"""Vision fallback: show the model only distinct, clearly clickable regions."""
import io
from typing import Literal, Optional

import ollama
from PIL import Image, ImageChops, ImageDraw
from playwright.sync_api import Page
from pydantic import BaseModel

from browser_harness.config import settings
from browser_harness.vision import CHALLENGE_RE

VISION_MODEL = "qwen2.5vl:3b"  # qwen2.5:3b cannot see images
MAX_REGIONS = 24
CELL_W, CELL_H, COLS = 200, 72, 4

# Clickable = semantic control or pointer cursor, on screen, and not covered.
REGIONS_JS = r"""
() => {
  const sel = 'a[href],button,input:not([type=hidden]),textarea,select,summary,label,' +
    '[onclick],[contenteditable="true"],[role=button],[role=link],[role=tab],' +
    '[role=menuitem],[role=checkbox],[role=radio],[role=option],[role=switch],[role=textbox]';
  const out = [];
  const visit = (root) => {
    for (const el of root.querySelectorAll('*')) {
      if (el.shadowRoot) visit(el.shadowRoot);
      const s = getComputedStyle(el);
      const pointerRoot = s.cursor === 'pointer' &&
        (!el.parentElement || getComputedStyle(el.parentElement).cursor !== 'pointer');
      if (!(el.matches(sel) || pointerRoot)) continue;
      if (el.disabled || el.getAttribute('aria-disabled') === 'true' ||
          s.visibility === 'hidden' || +s.opacity === 0) continue;
      const r = el.getBoundingClientRect();
      const x = Math.max(r.left, 0), y = Math.max(r.top, 0);
      const w = Math.min(r.right, innerWidth) - x, h = Math.min(r.bottom, innerHeight) - y;
      if (w < 8 || h < 8 || w * h > innerWidth * innerHeight * 0.4) continue;
      const hit = el.getRootNode().elementFromPoint(x + w / 2, y + h / 2);
      if (!hit || !el.contains(hit)) continue;
      const label = (el.getAttribute('aria-label') || el.innerText || el.placeholder ||
        el.title || '').replace(/\s+/g, ' ').trim().slice(0, 60);
      out.push({x, y, w, h, label});
    }
  };
  visit(document);
  return out;
}
"""


class VisionAction(BaseModel):
    thought: str
    action: Literal["click", "type", "press", "scroll", "done", "fail"]
    region: Optional[int] = None
    text: Optional[str] = None


def _same_look(a: Image.Image, b: Image.Image) -> bool:
    if abs(a.width - b.width) > 4 or abs(a.height - b.height) > 4:
        return False
    diff = ImageChops.difference(a.convert("L").resize((64, 24)), b.convert("L").resize((64, 24)))
    return sum(diff.histogram()[32:]) < 16  # under about 1% of pixels differ


def unique_regions(shot: Image.Image, boxes: list[dict]) -> list[tuple[dict, Image.Image]]:
    """Drop boxes that match an earlier one in both appearance and label."""
    kept = []
    for b in boxes:
        crop = shot.crop((int(b["x"]), int(b["y"]), int(b["x"] + b["w"]), int(b["y"] + b["h"])))
        if crop.convert("L").getextrema() in [(v, v) for v in range(256)]:
            continue  # blank patch
        if any(b["label"] == k["label"] and _same_look(crop, c) for k, c in kept):
            continue
        kept.append((b, crop))
        if len(kept) == MAX_REGIONS:
            break
    return kept


def contact_sheet(regions) -> bytes:
    rows = (len(regions) + COLS - 1) // COLS
    sheet = Image.new("RGB", (CELL_W * COLS, CELL_H * rows), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (_, crop) in enumerate(regions):
        x, y = (i % COLS) * CELL_W, (i // COLS) * CELL_H
        thumb = crop.convert("RGB")
        thumb.thumbnail((CELL_W - 8, CELL_H - 20))
        draw.rectangle((x, y, x + CELL_W - 1, y + CELL_H - 1), outline="red")
        draw.text((x + 4, y + 3), str(i + 1), fill="red")
        sheet.paste(thumb, (x + 4, y + 16))
    buf = io.BytesIO()
    sheet.save(buf, format="PNG")
    return buf.getvalue()


def still_there(page: Page, box: dict, crop: Image.Image) -> bool:
    """Recheck just before clicking: same place, same look, still on top."""
    shot = Image.open(io.BytesIO(page.screenshot(scale="css", animations="disabled")))
    for b in page.evaluate(REGIONS_JS):
        if b["label"] == box["label"] and all(abs(b[k] - box[k]) <= 4 for k in "xywh"):
            x, y = int(box["x"]), int(box["y"])
            now = shot.crop((x, y, int(box["x"] + box["w"]), int(box["y"] + box["h"])))
            return _same_look(now, crop)
    return False


def vision_step(client: ollama.Client, page: Page, goal: str, why: str) -> tuple[str, str]:
    """Run one fallback action. Returns (kind, description)."""
    if CHALLENGE_RE.search(f"{page.url} {page.title()}"):
        return "fail", "Human verification or block page: handle it by hand, then rerun."
    shot = Image.open(io.BytesIO(page.screenshot(scale="css", animations="disabled")))
    regions = unique_regions(shot, page.evaluate(REGIONS_JS))
    listing = "\n".join(f"{i}: {b['label'] or '(icon)'}" for i, (b, _) in enumerate(regions, 1))
    message = {
        "role": "user",
        "content": (
            f"GOAL: {goal}\nPAGE: {page.title()}\nThe normal step failed: {why}\n"
            f"REGIONS:\n{listing or '(none)'}\n"
            "Choose one action. click and type need a region number from the image; "
            "type and press need text (press takes a key name such as Enter or Escape). "
            "Reply as JSON."
        ),
    }
    if regions:
        message["images"] = [contact_sheet(regions)]
    before = None
    try:
        reply = client.chat(
            model=VISION_MODEL,
            messages=[message],
            format=VisionAction.model_json_schema(),
            options={"temperature": 0.0, "num_ctx": settings.ollama_num_ctx},
        )
        a = VisionAction.model_validate_json(reply.message.content)
        if a.action in ("done", "fail"):
            return a.action, a.thought
        if a.action == "scroll":
            page.mouse.wheel(0, 600)
        elif a.action == "press" and a.text:
            page.keyboard.press(a.text)
        elif a.action in ("click", "type") and a.region and 1 <= a.region <= len(regions):
            if a.action == "type" and not a.text:
                return "noop", "vision: type without text"
            b, crop = regions[a.region - 1]
            if not still_there(page, b, crop):
                return "noop", "vision: target moved, changed or got covered; not clicked"
            before = (page.url, page.screenshot(scale="css", animations="disabled"))
            page.mouse.click(b["x"] + b["w"] / 2, b["y"] + b["h"] / 2)
            if a.action == "type":
                if page.evaluate(
                    "() => { const e = document.activeElement; return !!e && "
                    "(e.isContentEditable || /^(INPUT|TEXTAREA)$/.test(e.tagName)); }"
                ):
                    page.keyboard.press("ControlOrMeta+a")
                page.keyboard.type(a.text)
        else:
            return "noop", f"vision: invalid {a.action}"
    except Exception as exc:  # bad JSON, missing model, bad key name, page closed
        return "noop", f"vision failed: {str(exc)[:150]}"
    page.wait_for_timeout(800)
    target = f" region {a.region} '{regions[a.region - 1][0]['label']}'" if a.action in ("click", "type") else ""
    if a.action == "click" and not page.is_closed():
        if before == (page.url, page.screenshot(scale="css", animations="disabled")):
            return "noop", f"vision click{target}: no visible effect, try something else"
    return "acted", f"vision {a.action}{target} {a.text or ''}".strip()