from dataclasses import dataclass
from typing import List
from playwright.sync_api import Page

# JavaScript that finds visible interactive elements, assigns a stable data-bh-id,
# and returns a compact representation suited for a 3B model's context window.
DISTILL_JS = """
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
    const text = (el.innerText || el.value || '').replace(/\s+/g, ' ').trim().slice(0, 80);

    results.push({
      id,
      tag,
      type,
      role,
      label: aria || placeholder || text || '(no label)',
      href: tag === 'a' ? (el.getAttribute('href') || '').slice(0, 80) : '',
    });
  }
  return results;
}
"""


@dataclass
class DomElement:
    id: int
    tag: str
    type: str
    role: str
    label: str
    href: str


def distill_page(page: Page, max_elements: int = 60) -> tuple[str, List[DomElement]]:
    raw = page.evaluate(DISTILL_JS, max_elements)
    elements = [DomElement(**item) for item in raw]
    lines = []
    for e in elements:
        meta = e.tag
        if e.type:
            meta += f" type={e.type}"
        elif e.role:
            meta += f" role={e.role}"
        line = f"[{e.id}] <{meta}> {e.label}"
        if e.href:
            line += f" -> {e.href}"
        lines.append(line)
    return "\n".join(lines), elements
