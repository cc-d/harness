from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import re
from playwright.sync_api import Page

CHALLENGE_RE = re.compile(
    r"(captcha|recaptcha|hcaptcha|turnstile|cf-challenge|verify you are human|"
    r"checking your browser|access denied|bot detection|unusual traffic)",
    re.IGNORECASE,
)


@dataclass
class ScreenState:
    screenshot: Path
    url: str
    title: str
    width: int
    height: int
    frames: int
    challenge_hint: str


def capture_screen(page: Page, output_dir: str, tag: str, full_page: bool = False, timeout_ms: int = 10000) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    safe_tag = re.sub(r"[^a-zA-Z0-9_-]+", "_", tag)[:40]
    path = out_dir / f"{ts}_{safe_tag}.png"
    page.screenshot(
        path=str(path),
        full_page=full_page,
        animations="disabled",
        timeout=timeout_ms,
    )
    return path


def inspect_screen(page: Page, output_dir: str, tag: str, full_page: bool = False, timeout_ms: int = 10000) -> ScreenState:
    shot = capture_screen(page, output_dir=output_dir, tag=tag, full_page=full_page, timeout_ms=timeout_ms)
    viewport = page.viewport_size or {"width": 1280, "height": 720}
    frames = page.frames
    frame_urls = " ".join(f.url for f in frames if f.url)
    match = CHALLENGE_RE.search(f"{page.url} {frame_urls}")
    return ScreenState(
        screenshot=shot,
        url=page.url,
        title=page.title(),
        width=int(viewport["width"]),
        height=int(viewport["height"]),
        frames=len(frames),
        challenge_hint=match.group(0) if match else "",
    )