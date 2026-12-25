"""Handles new tabs, JavaScript dialogs, file pickers and permissions."""
import os
from pathlib import Path

from playwright.sync_api import Page


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:  # no terminal: take the safe default
        return ""


class Tabs:
    def __init__(self) -> None:
        self.start = None
        self.stack: list[Page] = []
        self.seen: set[Page] = set()
        self.count = 0  # dialogs, pickers and popups handled
        self.notes: list[str] = []

    def current(self, page: Page) -> Page:
        """Newest open tab that descends from the harness's starting tab."""
        if page is not self.start:
            self.start, self.stack = page, [page]
            self._watch(page)
            self._grant(page)
        while len(self.stack) > 1 and self.stack[-1].is_closed():
            self.stack.pop()
        return self.stack[-1]

    def _watch(self, page: Page) -> None:
        if page not in self.seen:
            self.seen.add(page)
            page.on("popup", self._popup)
            page.on("dialog", self._dialog)
            page.on("filechooser", self._files)

    def _note(self, text: str) -> None:
        self.count += 1
        self.notes.append(text)

    def _popup(self, page: Page) -> None:
        self._watch(page)
        self.stack.append(page)
        self._note("switched to new tab")

    def _dialog(self, dialog) -> None:
        if dialog.type == "beforeunload":
            dialog.accept()
            self._note("beforeunload dialog accepted")
            return
        print(f"\n[{dialog.type}] {dialog.message}")
        if dialog.type == "alert":
            dialog.accept()
            answer = "acknowledged"
        elif dialog.type == "prompt":
            text = ask("Text to submit (blank cancels): ")
            dialog.accept(text) if text else dialog.dismiss()
            answer = "answered" if text else "cancelled"
        else:  # confirm
            yes = ask("Accept? [y/N] ").lower() == "y"
            dialog.accept() if yes else dialog.dismiss()
            answer = "accepted" if yes else "cancelled"
        self._note(f"{dialog.type} dialog {answer}: {dialog.message[:80]}")

    def _files(self, chooser) -> None:
        # Only you pick files; the model never supplies a path.
        path = Path(ask("\nFile to upload (full path, blank skips): ")).expanduser()
        if path.is_file():
            chooser.set_files(str(path))
            self._note(f"uploaded {path.name}")
        else:
            self._note("file picker skipped")

    def _grant(self, page: Page) -> None:
        """Opt-in, e.g. BH_PERMISSIONS=geolocation,notifications"""
        names = [n for n in os.getenv("BH_PERMISSIONS", "").split(",") if n]
        if names:
            try:
                page.context.grant_permissions(names)
            except Exception as exc:
                print(f"Could not grant permissions: {exc}")

    def is_popup(self) -> bool:
        return len(self.stack) > 1

    def close_current(self) -> bool:
        if len(self.stack) <= 1:
            return False
        tab = self.stack.pop()
        if not tab.is_closed():
            tab.close()
        self._note("closed popup tab and returned to previous tab")
        return True

    def drain(self) -> str:
        text, self.notes = "; ".join(self.notes), []
        return text