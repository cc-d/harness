from collections import deque
import json
from pathlib import Path
from typing import List
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import ollama
from playwright.sync_api import Error as PlaywrightError, Page

from browser_harness.config import settings
from browser_harness.dom_distiller import DomElement, distill_page, safe_evaluate, scroll_summary
from browser_harness.events import Tabs
from browser_harness.fallback import vision_step
from browser_harness.schemas import BrowserAction

PROMPT_PATH = Path(__file__).parent / "prompts" / "system.txt"
ELEMENT_TIMEOUT_MS = 3000  # fail fast, then fall back
DATA_EXTENSIONS = {".txt", ".md"}
TRUNCATION_NOTE = "\n...[truncated]"
MAX_HISTORY_IN_PROMPT = 10

TRACKING_QUERY_PARAMS = {
    "advn",
    "bb",
    "cmpid",
    "fbclid",
    "fccid",
    "from",
    "gclid",
    "pub",
    "ref",
    "rgtk",
    "sp",
    "tk",
    "vjs",
    "xkcb",
    "xpse",
}


def normalize_url(url: str) -> str:
    """Canonical URL for loop detection and visited tracking (keeps job/page params)."""
    if not url:
        return ""
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/") or "/"
    kept = sorted(
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=False)
        if k.lower() not in TRACKING_QUERY_PARAMS and not k.lower().startswith("utm_")
    )
    return urlunsplit((scheme, netloc, path, urlencode(kept), ""))


def extract_job_key(url: str) -> str | None:
    """Return a stable job identifier when present (e.g., Indeed jk/vjk)."""
    if not url:
        return None
    parts = urlsplit(url)
    host = parts.netloc.lower()
    if "indeed." in host:
        params = dict(parse_qsl(parts.query, keep_blank_values=False))
        jid = params.get("jk") or params.get("vjk")
        if jid:
            return f"indeed:{jid}"
    return None


def is_apply_or_action_url(url: str) -> bool:
    """True for apply/submission endpoints that should never be skipped as visited listings."""
    if not url:
        return False
    parts = urlsplit(url)
    host = parts.netloc.lower()
    path = parts.path.lower()
    if host.startswith("smartapply."):
        return True
    return any(
        token in path
        for token in ("/apply", "/applystart", "/indeedapply", "/postapply", "/smartapply")
    )


def short_url_tag(url: str) -> str:
    """Compact path+key label for history lines."""
    if not url:
        return "?"
    parts = urlsplit(url)
    path = parts.path or "/"
    params = dict(parse_qsl(parts.query, keep_blank_values=False))
    bits = []
    for key in ("jk", "vjk", "start", "page"):
        if key in params:
            bits.append(f"{key}={params[key]}")
    suffix = f"?{'&'.join(bits)}" if bits else ""
    return f"{parts.netloc}{path}{suffix}"[:60]


def load_data_context(data_dir: str | Path | None, max_chars: int) -> tuple[str, list[str]]:
    """Load .txt and .md files from data_dir up to max_chars total."""
    if not data_dir or max_chars <= 0:
        return "", []
    root = Path(data_dir).expanduser().resolve()
    if not root.is_dir():
        return "", []

    chunks: list[str] = []
    loaded: list[str] = []
    used = 0
    truncated = False

    paths = sorted(
        (
            p for p in root.rglob("*")
            if p.suffix.lower() in DATA_EXTENSIONS
            and not any(part.startswith(".") for part in p.relative_to(root).parts)
        ),
        key=lambda p: p.relative_to(root).as_posix(),
    )

    for path in paths:
        if not path.is_file() or not path.resolve().is_relative_to(root):
            continue
        text = path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        rel = path.relative_to(root).as_posix()
        sep = "\n\n" if chunks else ""
        header = f"{sep}--- {rel} ---\n"
        remaining = max_chars - used - len(header)
        if remaining <= 0:
            truncated = True
            break
        if len(text) > remaining:
            keep = max(0, remaining - len(TRUNCATION_NOTE))
            if keep == 0:
                truncated = True
                break
            chunks.append(header + text[:keep].rstrip() + TRUNCATION_NOTE)
            loaded.append(rel)
            used += len(header) + keep + len(TRUNCATION_NOTE)
            truncated = True
            break
        chunks.append(header + text)
        loaded.append(rel)
        used += len(header) + len(text)

    result = "".join(chunks)
    if truncated and not result.endswith(TRUNCATION_NOTE):
        if len(result) + len(TRUNCATION_NOTE) <= max_chars:
            result += TRUNCATION_NOTE
        elif max_chars > len(TRUNCATION_NOTE):
            result = result[: max_chars - len(TRUNCATION_NOTE)].rstrip() + TRUNCATION_NOTE
    return result, loaded


# Current field contents (never passwords) and whether each is a search box.
FIELDS_JS = """() => Object.fromEntries([...document.querySelectorAll('[data-bh-id]')]
  .filter(e => /^(INPUT|TEXTAREA)$/.test(e.tagName) &&
    !['password','hidden','checkbox','radio','submit','button'].includes(e.type))
  .map(e => [e.dataset.bhId, {value: e.value.slice(0, 80),
    search: e.type === 'search' || e.name === 'q' || e.getAttribute('role') === 'searchbox'}]))"""


class BrowserAgent:
    def __init__(
        self,
        data_dir: str | Path | None = None,
        max_data_chars: int | None = None,
    ) -> None:
        self.client = ollama.Client(host=settings.ollama_host)
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        chosen_dir = settings.data_dir if data_dir is None else data_dir
        chosen_limit = settings.max_data_chars if max_data_chars is None else max_data_chars
        self.data_context, self.data_files = load_data_context(chosen_dir, chosen_limit)
        self.history: List[str] = []
        self.goal = ""
        self.stuck = ""
        self.last_signature = None
        self.tabs = Tabs()
        self.skipped = 0
        self.visited_urls: set[str] = set()
        self.visited_job_keys: set[str] = set()
        self.recent_actions: deque[tuple[str, str, str]] = deque(maxlen=12)
        self.blocked_streak = 0
        self.pending_feedback = ""
        self._blocked_result = ""
        self._last_step_tag = "?"

    def _record_visited(self, url: str) -> None:
        norm = normalize_url(url)
        if norm:
            self.visited_urls.add(norm)
        jk = extract_job_key(url)
        if jk:
            self.visited_job_keys.add(jk)

    def _is_visited_element(self, el: DomElement, current_norm: str) -> bool:
        if el.tag != "a" or not el.full_url:
            return False
        if is_apply_or_action_url(el.full_url):
            return False
        el_jk = extract_job_key(el.full_url)
        if el_jk and el_jk in self.visited_job_keys:
            return True
        el_norm = normalize_url(el.full_url)
        return bool(el_norm and el_norm != current_norm and el_norm in self.visited_urls)

    def _action_target_key(self, action: BrowserAction, by_id: dict[int, DomElement]) -> str:
        if action.action == "goto" and action.text:
            return normalize_url(action.text)
        if action.action in ("click", "type") and action.element_id is not None:
            el = by_id.get(action.element_id)
            if el is None:
                return f"id:{action.element_id}"
            url_key = normalize_url(el.full_url) if el.full_url else ""
            return f"{el.label[:40]}|{url_key}"
        if action.action == "press":
            return action.text or ""
        if action.action == "scroll":
            return action.direction or "down"
        return ""

    def decide(self, goal: str, page: Page) -> BrowserAction:
        self.goal, self.stuck, self._blocked_result = goal, "", ""
        page = self.tabs.current(page)
        current_url = page.url or ""
        current_norm = normalize_url(current_url)
        self._last_step_tag = short_url_tag(current_url)
        self._record_visited(current_url)

        # Clear old ids so two elements never share one.
        safe_evaluate(
            page,
            "() => document.querySelectorAll('[data-bh-id]')"
            ".forEach(e => e.removeAttribute('data-bh-id'))",
        )
        dom_text, elements = distill_page(
            page,
            max_elements=settings.max_dom_elements,
            is_visited=lambda el: self._is_visited_element(el, current_norm),
        )
        by_id = {e.id: e for e in elements}
        fields = safe_evaluate(page, FIELDS_JS)
        lines = dom_text.split("\n")
        for i, e in enumerate(elements):
            value = fields.get(str(e.id), {}).get("value")
            if value:
                lines[i] += f' (already contains "{value}")'
        dom_text = "\n".join(lines)
        recent = (
            "\n".join(self.history[-MAX_HISTORY_IN_PROMPT:])
            if self.history
            else "None yet."
        )
        context_block = f"CONTEXT DATA:\n{self.data_context}\n\n" if self.data_context else ""
        tab_status = (
            "popup tab (use 'close_tab' when done to return to listings)"
            if self.tabs.is_popup()
            else "main tab"
        )
        feedback_block = f"LAST ISSUE: {self.pending_feedback}\n\n" if self.pending_feedback else ""
        self.pending_feedback = ""
        user_prompt = (
            f"GOAL: {goal}\n\n"
            f"{context_block}"
            f"CURRENT URL: {current_url}\n"
            f"TITLE: {page.title()}\n"
            f"TAB STATUS: {tab_status}\n"
            f"SCROLL: {scroll_summary(page)}\n"
            f"VISITED: {len(self.visited_urls)} page(s), {len(self.visited_job_keys)} job(s)\n\n"
            f"{feedback_block}"
            f"INTERACTIVE ELEMENTS:\n{dom_text or '(none visible)'}\n\n"
            f"RECENT HISTORY:\n{recent}"
        )
        action = self._ask(user_prompt)
        if action is None:
            self.stuck = "the text model returned an invalid action twice"
            return BrowserAction(thought=self.stuck, action="wait")

        field = fields.get(str(action.element_id), {})
        if action.action == "type" and field.get("value") == action.text:
            self.skipped += 1
            if field.get("search"):  # submit instead of retyping
                page.locator(f'[data-bh-id="{action.element_id}"]').focus()
                return BrowserAction(
                    thought="already typed; submitting", action="press", text="Enter"
                )
            if self.skipped > 1:
                self.stuck = "kept retyping a field that is already filled"
            return BrowserAction(
                thought=f"[{action.element_id}] is already filled; pick a different element",
                action="wait",
            )
        self.skipped = 0

        target_key = self._action_target_key(action, by_id)
        action_entry = (current_norm, action.action, target_key)

        if action.action == "goto" and action.text:
            target_norm = normalize_url(action.text)
            if target_norm == current_norm or (
                target_norm in self.visited_urls and action_entry in self.recent_actions
            ):
                self.blocked_streak += 1
                msg = (
                    f"BLOCKED: already on or repeatedly navigating to {action.text}. "
                    "Do NOT use 'goto' for this URL again. Click an unvisited link, "
                    "scroll down, or use 'close_tab'/'back'."
                )
                self._blocked_result = msg
                self.pending_feedback = msg
                if self.blocked_streak >= 2:
                    self.stuck = "repeatedly tried goto to the same URL"
                self.recent_actions.append(action_entry)
                return action
            self.blocked_streak = 0
        elif action.action == "click" and action.element_id in by_id:
            target_el = by_id[action.element_id]
            if self._is_visited_element(target_el, current_norm):
                self.blocked_streak += 1
                msg = (
                    f"BLOCKED: '{target_el.label[:50]}' is already [VISITED]. "
                    "Pick an unvisited item, scroll down, or click the next-page link."
                )
                self._blocked_result = msg
                self.pending_feedback = msg
                if self.blocked_streak >= 2:
                    self.stuck = f"repeatedly clicked visited link '{target_el.label[:50]}'"
                self.recent_actions.append(action_entry)
                return action
            self.blocked_streak = 0
        else:
            self.blocked_streak = 0

        signature = (current_norm, dom_text, action.action, target_key, action.text)
        if not elements and action.action not in ("goto", "back", "close_tab"):
            self.stuck = "no interactive elements were found"
        elif action.action == "fail":
            self.stuck = action.summary or "the text model gave up"
        elif action.action in ("click", "type", "press"):
            if signature == self.last_signature:
                self.stuck = "the same action repeated with no visible change"
            elif self.recent_actions.count(action_entry) >= 2:
                self.stuck = f"loop detected: repeated {action.action} on {target_key[:60]}"
        self.last_signature = signature
        self.recent_actions.append(action_entry)
        return action

    def _ask(self, user_prompt: str) -> BrowserAction | None:
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        for _ in range(2):
            reply = self.client.chat(
                model=settings.ollama_model,
                messages=messages,
                format=BrowserAction.model_json_schema(),
                options={
                    "temperature": settings.ollama_temperature,
                    "num_ctx": settings.ollama_num_ctx,
                },
            ).message.content
            try:
                data = json.loads(reply)
                if data.get("action") in ("done", "fail") and not data.get("summary"):
                    data["summary"] = data.get("thought") or data["action"]
                return BrowserAction.model_validate(data)
            except (ValueError, AttributeError) as exc:
                print(f"Invalid model reply: {reply[:200]!r}")
                messages += [
                    {"role": "assistant", "content": reply},
                    {
                        "role": "user",
                        "content": f"Invalid: {str(exc)[:200]}. Reply with corrected JSON.",
                    },
                ]
        return None

    def execute(self, page: Page, action: BrowserAction) -> str:
        page = self.tabs.current(page)
        result = self._run(page, action)
        notes = self.tabs.drain()
        return f"{result} | {notes}" if notes else result

    def _run(self, page: Page, action: BrowserAction) -> str:
        if self._blocked_result and not self.stuck:
            return self._blocked_result
        if not self.stuck:
            handled = self.tabs.count
            try:
                return self._dom_execute(page, action)
            except PlaywrightError as exc:
                if action.action not in ("click", "type", "press"):
                    raise
                if self.tabs.count != handled:  # it did fire; don't click twice
                    return f"{action.action} triggered a browser event"
                self.stuck = f"{action.action} failed: {str(exc).splitlines()[0]}"
        kind, result = vision_step(self.client, page, self.goal, self.stuck)
        # cli.py stops on action.action, so reflect what the fallback decided.
        if kind in ("done", "fail"):
            action.action, action.summary = kind, result
        else:
            action.action = "wait"
        return result

    def _dom_execute(self, page: Page, action: BrowserAction) -> str:
        act = action.action
        if act == "goto" and action.text:
            page.goto(
                action.text,
                wait_until="domcontentloaded",
                timeout=settings.browser_timeout_ms,
            )
            self._record_visited(page.url)
            return f"goto {action.text}"
        if act == "back":
            before = page.url
            page.go_back(
                wait_until="domcontentloaded",
                timeout=settings.browser_timeout_ms,
            )
            page.wait_for_timeout(500)
            self._record_visited(page.url)
            if page.url == before:
                return "back (no previous page in this tab)"
            return f"back -> {page.url}"
        if act == "close_tab":
            if self.tabs.close_current():
                restored = self.tabs.current(self.tabs.start)
                return f"close_tab -> {restored.url}"
            return "cannot close_tab: already on the main tab (use 'back', 'scroll', or click an unvisited link)"
        if act in ("click", "type") and action.element_id is not None:
            loc = page.locator(f'[data-bh-id="{action.element_id}"]')
            if act == "click":
                loc.click(timeout=ELEMENT_TIMEOUT_MS)
                page.wait_for_timeout(800)
                self._record_visited(page.url)
                return f"click [{action.element_id}]"
            loc.fill(action.text, timeout=ELEMENT_TIMEOUT_MS)
            return f'type [{action.element_id}] "{action.text}"'
        if act == "press" and action.text:
            page.keyboard.press(action.text)
            page.wait_for_timeout(800)
            self._record_visited(page.url)
            return f"press {action.text}"
        if act == "scroll":
            page.mouse.wheel(0, -600 if action.direction == "up" else 600)
            page.wait_for_timeout(500)
            return f"scroll {action.direction or 'down'}"
        if act == "wait":
            page.wait_for_timeout(2000)
            return "wait 2s"
        if act == "done":
            return f"done: {action.summary or ''}"
        if act == "fail":
            return f"fail: {action.summary or ''}"
        return f"noop (invalid args for {act})"

    def record(self, step: int, action: BrowserAction, result: str) -> None:
        print(f"  result: {result}")
        self.history.append(f"Step {step} [{self._last_step_tag}]: {result} ({action.thought})")
