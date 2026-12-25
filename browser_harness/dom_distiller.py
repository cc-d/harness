from dataclasses import dataclass
from typing import Callable, List
from playwright.sync_api import Error as PlaywrightError, Page

# JavaScript that finds visible interactive elements, assigns a stable data-bh-id,
# and returns a compact representation suited for a small model's context window.
DISTILL_JS = r"""
(maxElements) => {
  const selector = 'a, button, input, textarea, select, [role="button"], [role="link"], [role="textbox"], [contenteditable="true"]';
  const nodes = Array.from(document.querySelectorAll(selector));
  const results = [];
  let idCounter = 1;

  for (const el of nodes) {
    if (results.length >= maxElements) break;

    const rect = el.getBoundingClientRect();
    const style = window.getComputedStyle(el);
    if (
      rect.width < 2 ||
      rect.height < 2 ||
      style.visibility === 'hidden' ||
      style.display === 'none' ||
      parseFloat(style.opacity || '1') === 0
    ) {
      continue;
    }

    // Only keep elements roughly near or inside the viewport
    if (rect.bottom < -100 || rect.top > window.innerHeight + 300) {
      continue;
    }

    const id = idCounter++;
    el.setAttribute('data-bh-id', String(id));

    const tag = el.tagName.toLowerCase();
    const type = el.getAttribute('type') || '';
    const role = el.getAttribute('role') || '';
    const aria = el.getAttribute('aria-label') || '';
    const placeholder = el.getAttribute('placeholder') || '';
    const title = el.getAttribute('title') || '';
    const text = (el.innerText || el.value || '').replace(/\s+/g, ' ').trim().slice(0, 80);

    results.push({
      id,
      tag,
      type,
      role,
      label: aria || placeholder || text || title || '(no label)',
      href: tag === 'a' ? (el.getAttribute('href') || '').slice(0, 60) : '',
      full_url: tag === 'a' ? (el.href || '') : '',
    });
  }
  return results;
}
"""

SCROLL_JS = """
() => ({
  y: Math.round(window.scrollY || 0),
  vh: Math.round(window.innerHeight || 0),
  sh: Math.round(Math.max(document.documentElement.scrollHeight || 0, document.body ? document.body.scrollHeight : 0))
})
"""


def safe_evaluate(page: Page, script: str, arg=None, retries: int = 5):
    for attempt in range(retries):
        try:
            page.wait_for_load_state("domcontentloaded")
            return page.evaluate(script, arg)
        except PlaywrightError as e:
            navigating = "Execution context was destroyed" in str(e)
            if not navigating or attempt == retries - 1:
                raise
            page.wait_for_timeout(500)


@dataclass
class DomElement:
    id: int
    tag: str
    type: str
    role: str
    label: str
    href: str
    full_url: str = ""


def scroll_info(page: Page) -> dict:
    try:
        s = safe_evaluate(page, SCROLL_JS)
    except PlaywrightError:
        return {"y": 0, "vh": 0, "sh": 0, "at_top": False, "at_bottom": False, "fits": False}
    y, vh, sh = s["y"], s["vh"], s["sh"]
    fits = sh <= vh + 20
    bottom = min(y + vh, sh)
    return {
        "y": y,
        "vh": vh,
        "sh": sh,
        "bottom": bottom,
        "fits": fits,
        "at_top": y <= 20,
        "at_bottom": fits or bottom >= sh - 40,
    }


def scroll_summary(page: Page, info: dict | None = None) -> str:
    s = scroll_info(page) if info is None else info
    if not s["sh"]:
        return "unknown"
    if s["fits"]:
        return "fits in viewport (no scrolling needed)"
    pct = min(100, round(s["bottom"] / max(s["sh"], 1) * 100))
    if s["at_top"]:
        pos = "at top, more below"
    elif s["at_bottom"]:
        pos = "at bottom — do NOT scroll down; click Next Page or an unvisited item"
    else:
        pos = "middle, more above and below"
    return f"{s['y']}-{s['bottom']} of {s['sh']}px ({pct}%, {pos})"


def _short_href(full_url: str, raw_href: str) -> str:
    """Keep only useful pagination/nav hints; drop noisy tracking URLs like /rc/clk?..."""
    if not raw_href:
        return ""
    if raw_href.startswith("#") or raw_href.startswith("javascript:"):
        return ""
    lower = (full_url or raw_href).lower()
    if any(k in lower for k in ("start=", "page=", "/next", "/apply", "smartapply")):
        return raw_href[:40]
    return ""


def distill_page(
    page: Page,
    max_elements: int = 60,
    is_visited: Callable[[DomElement], bool] | None = None,
) -> tuple[str, List[DomElement]]:
    raw = safe_evaluate(page, DISTILL_JS, max_elements)
    elements = [DomElement(**item) for item in raw]
    lines = []
    for e in elements:
        meta = e.tag
        if e.type:
            meta += f" type={e.type}"
        elif e.role:
            meta += f" role={e.role}"
        visited = " [VISITED]" if (is_visited and is_visited(e)) else ""
        line = f"[{e.id}] <{meta}>{visited} {e.label}"
        hint = _short_href(e.full_url, e.href)
        if hint:
            line += f" -> {hint}"
        lines.append(line)
    return "\n".join(lines), elements
