import argparse
from playwright.sync_api import Page, sync_playwright
from rich.console import Console

from browser_harness.agent import BrowserAgent
from browser_harness.config import settings

console = Console()


def _pick_page(context, reuse_existing_tab: bool) -> tuple[Page, bool]:
    """Return (page, created_by_harness)."""
    pages = [p for p in context.pages if not p.is_closed()]
    if reuse_existing_tab and pages:
        # Prefer the last non-devtools tab if available
        for p in reversed(pages):
            if not p.url.startswith("devtools://"):
                return p, False
        return pages[-1], False
    return context.new_page(), True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run browser-harness against an existing debug-enabled Chrome instance."
    )
    parser.add_argument("goal", help="Natural language goal for the browser agent.")
    parser.add_argument(
        "--cdp-url",
        default=settings.cdp_url,
        help="Chrome DevTools Protocol endpoint (e.g. http://localhost:9222).",
    )
    parser.add_argument(
        "--url",
        default=None,
        help="Optional starting URL. If omitted, stays on the current tab.",
    )
    parser.add_argument(
        "--new-tab",
        action="store_true",
        help="Open a new tab instead of reusing an existing open tab.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=settings.max_steps,
        help="Max agent steps.",
    )
    args = parser.parse_args()

    reuse_existing_tab = not args.new_tab and settings.reuse_existing_tab
    agent = BrowserAgent()

    with sync_playwright() as p:
        browser = p.chromium.connect_over_cdp(args.cdp_url)
        context = browser.contexts[0] if browser.contexts else browser.new_context()
        page, created_page = _pick_page(context, reuse_existing_tab=reuse_existing_tab)
        page.set_default_timeout(settings.browser_timeout_ms)

        console.print(f"[bold cyan]CDP:[/bold cyan] {args.cdp_url}")
        console.print(f"[bold cyan]Tab URL:[/bold cyan] {page.url or '(blank)'}")
        console.print(f"[bold cyan]Model:[/bold cyan] {settings.ollama_model}")
        console.print(f"[bold cyan]Goal:[/bold cyan] {args.goal}\n")

        if args.url:
            page.goto(args.url, wait_until="domcontentloaded")
        elif settings.navigate_on_start and not page.url:
            page.goto("https://duckduckgo.com", wait_until="domcontentloaded")

        try:
            for step in range(1, args.max_steps + 1):
                action = agent.decide(args.goal, page)
                console.print(f"[bold yellow]Step {step}[/bold yellow] -> {action.model_dump_json()}")

                result = agent.execute(page, action)
                agent.record(step, action, result)

                if action.action == "done":
                    console.print(f"\n[bold green]DONE:[/bold green] {action.summary}")
                    break
                if action.action == "fail":
                    console.print(f"\n[bold red]FAILED:[/bold red] {action.summary}")
                    break
            else:
                console.print("\n[bold red]Reached max steps without finishing.[/bold red]")
        finally:
            if created_page and not page.is_closed():
                page.close()
            # Detach CDP client without killing the user's Chrome process
            try:
                browser.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()