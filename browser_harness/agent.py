from pathlib import Path
from typing import List
import ollama
from playwright.sync_api import Page

from browser_harness.config import settings
from browser_harness.dom_distiller import distill_page
from browser_harness.schemas import BrowserAction

PROMPT_PATH = Path(__file__).parent / "prompts" / "system.txt"


class BrowserAgent:
    def __init__(self) -> None:
        self.client = ollama.Client(host=settings.ollama_host)
        self.system_prompt = PROMPT_PATH.read_text(encoding="utf-8")
        self.history: List[str] = []

    def decide(self, goal: str, page: Page) -> BrowserAction:
        dom_text, _ = distill_page(page, max_elements=settings.max_dom_elements)
        recent_history = "\n".join(self.history[-6:]) if self.history else "None yet."

        user_prompt = (
            f"GOAL: {goal}\n\n"
            f"CURRENT URL: {page.url}\n"
            f"TITLE: {page.title()}\n\n"
            f"INTERACTIVE ELEMENTS:\n{dom_text or '(none visible)'}\n\n"
            f"RECENT HISTORY:\n{recent_history}"
        )

        response = self.client.chat(
            model=settings.ollama_model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format=BrowserAction.model_json_schema(),
            options={
                "temperature": settings.ollama_temperature,
                "num_ctx": settings.ollama_num_ctx,
            },
        )

        action = BrowserAction.model_validate_json(response.message.content)
        return action

    def execute(self, page: Page, action: BrowserAction) -> str:
        act = action.action
        timeout = settings.browser_timeout_ms

        if act == "goto" and action.text:
            page.goto(action.text, wait_until="domcontentloaded", timeout=timeout)
            return f"goto {action.text}"

        if act == "click" and action.element_id is not None:
            loc = page.locator(f'[data-bh-id="{action.element_id}"]')
            loc.click(timeout=timeout)
            page.wait_for_timeout(800)
            return f"click [{action.element_id}]"

        if act == "type" and action.element_id is not None and action.text is not None:
            loc = page.locator(f'[data-bh-id="{action.element_id}"]')
            loc.fill(action.text, timeout=timeout)
            return f'type [{action.element_id}] "{action.text}"'

        if act == "press" and action.text:
            page.keyboard.press(action.text)
            page.wait_for_timeout(800)
            return f"press {action.text}"

        if act == "scroll":
            delta = 600 if action.direction != "up" else -600
            page.mouse.wheel(0, delta)
            page.wait_for_timeout(500)
            return f"scroll {action.direction or 'down'}"

        if act == "wait":
            page.wait_for_timeout(2000)
            return "wait 2s"

        if act in ("done", "fail"):
            return f"{act}: {action.summary or ''}"

        return f"noop (invalid args for {act})"

    def record(self, step: int, action: BrowserAction, result: str) -> None:
        self.history.append(f"Step {step}: {result} ({action.thought})")
