from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator


class BrowserAction(BaseModel):
    """Strict schema for Qwen 2.5 3B structured output."""

    thought: str = Field(
        description="Brief 1-sentence reasoning about the next step toward the goal."
    )
    action: Literal[
        "click",
        "type",
        "press",
        "goto",
        "scroll",
        "back",
        "close_tab",
        "wait",
        "done",
        "fail",
    ] = Field(
        description="The single action to execute."
    )
    element_id: Optional[int] = Field(
        default=None,
        description="Numeric ID of the target element from the DOM list (for click/type).",
    )
    text: Optional[str] = Field(
        default=None,
        description="Text to type (for 'type'), key name (for 'press'), or URL (for 'goto').",
    )
    direction: Optional[Literal["up", "down"]] = Field(
        default=None,
        description="Scroll direction (for 'scroll').",
    )
    summary: Optional[str] = Field(
        default=None,
        description="Final summary or error message (for 'done' or 'fail').",
    )

    @model_validator(mode="after")
    def validate_args(self) -> "BrowserAction":
        if self.action == "type" and (self.element_id is None or not self.text):
            raise ValueError("'type' requires element_id and non-empty text.")
        if self.action == "click" and self.element_id is None:
            raise ValueError("'click' requires element_id.")
        if self.action in ("goto", "press") and not self.text:
            raise ValueError(f"'{self.action}' requires non-empty text.")
        if self.action in ("done", "fail") and not self.summary:
            raise ValueError(f"'{self.action}' requires summary.")
        return self