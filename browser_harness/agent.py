from pathlib import Path
from typing import List

import ollama
from playwright.sync_api import Error as PlaywrightError, Page

from browser_harness.config import settings
from browser_harness.dom_distiller import distill_page
from browser_harness.events import Tabs
from browser_harness.fallback import vision_step
from browser_harness.schemas import BrowserAction

PROMPT_PATH = Path(__file__).parent / "prompts" / "system.txt"
ELEMENT_TIMEOUT_MS = 3000  # fail fast, then fall back


class BrowserAgent:
    def __init__(self) -> None:
        self.client = ollama.Client(host=settings.ollama_host)
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        self.history: List[str] = []
        self.goal = ""
        self.stuck = ""
        self.last_signature = None
        self.tabs = Tabs()

    def decide(self, goal: str, page: Page) -> BrowserAction:
        self.goal, self.stuck = goal, ""
        page = self.tabs.current(page)
        # Clear old ids so two elements never share one.
        page.evaluate("() => document.querySelectorAll('[data-bh-id]')"
                      ".forEach(e => e.removeAttribute('data-bh-id'))")
        dom_text, elements = distill_page(page, max_elements=settings.max_dom_elements)
        recent = "\n".join(self.history[-6:]) if self.history else "None yet."
        user_prompt = (
            f"GOAL: {goal}\n\nCURRENT URL: {page.url}\nTITLE: {page.title()}\n\n"
            f"INTERACTIVE ELEMENTS:\n{dom_text or '(none visible)'}\n\n"
            f"RECENT HISTORY:\n{recent}"
        )
        response = self.client.chat(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format=BrowserAction.model_json_schema(),
            options={"temperature": settings.ollama_temperature, "num_ctx": settings.ollama_num_ctx},
        )
        try:
            action = BrowserAction.model_validate_json(response.message.content)
        except ValueError:
            self.stuck = "the text model returned an invalid action"
            return BrowserAction(thought=self.stuck, action="wait")
        signature = (page.url, dom_text, action.action, action.element_id, action.text)
        if not elements and action.action != "goto":
            self.stuck = "no interactive elements were found"
        elif action.action == "fail":
            self.stuck = action.summary or "the text model gave up"
        elif signature == self.last_signature and action.action in ("click", "type", "press"):
            self.stuck = "the same action repeated with no visible change"
        self.last_signature = signature
        return action

    def execute(self, page: Page, action: BrowserAction) -> str:
        page = self.tabs.current(page)
        result = self._run(page, action)
        notes = self.tabs.drain()
        return f"{result} | {notes}" if notes else result

    def _run(self, page: Page, action: BrowserAction) -> str:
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
            page.goto(action.text, wait_until="domcontentloaded", timeout=settings.browser_timeout_ms)
            return f"goto {action.text}"
        if act in ("click", "type") and action.element_id is not None:
            loc = page.locator(f'[data-bh-id="{action.element_id}"]')
            if act == "click":
                loc.click(timeout=ELEMENT_TIMEOUT_MS)
                page.wait_for_timeout(800)
                return f"click [{action.element_id}]"
            loc.fill(action.text, timeout=ELEMENT_TIMEOUT_MS)
            return f'type [{action.element_id}] "{action.text}"'
        if act == "press" and action.text:
            page.keyboard.press(action.text)
            page.wait_for_timeout(800)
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
        return f"noop (invalid args for {act})"

    def record(self, step: int, action: BrowserAction, result: str) -> None:
        self.history.append(f"Step {step}: {result} ({action.thought})")