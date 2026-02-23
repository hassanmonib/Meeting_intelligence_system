"""Pydantic schemas for structured meeting output validation."""

from typing import Any

from pydantic import BaseModel, Field


class ActionItem(BaseModel):
    """Single action item from meeting extraction."""

    task: str = Field(..., description="Description of the task")
    assigned_to: str = Field(default="", description="Person assigned to the task")
    deadline: str = Field(default="", description="Deadline for the task")


class StructuredExtraction(BaseModel):
    """Structured output from LLM extraction; must match API contract."""

    meeting_summary: str = Field(default="", description="Brief meeting summary")
    decisions: list[str] = Field(default_factory=list, description="Decisions made")
    action_items: list[ActionItem] = Field(
        default_factory=list, description="Action items with assignee and deadline"
    )
    risks: list[str] = Field(default_factory=list, description="Identified risks")
    follow_up_questions: list[str] = Field(
        default_factory=list, description="Questions to follow up"
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructuredExtraction":
        """Build from raw dict, normalizing action_items to ActionItem list."""
        raw = dict(data)
        items = raw.get("action_items") or []
        normalized = []
        for item in items:
            if isinstance(item, dict):
                normalized.append(
                    ActionItem(
                        task=item.get("task", ""),
                        assigned_to=item.get("assigned_to", ""),
                        deadline=item.get("deadline", ""),
                    )
                )
            elif isinstance(item, ActionItem):
                normalized.append(item)
        raw["action_items"] = normalized
        return cls.model_validate(raw)


def transcript_segment_schema() -> type[BaseModel]:
    """Schema for a single speaker-tagged transcript segment."""

    class TranscriptSegment(BaseModel):
        speaker: str
        text: str

    return TranscriptSegment
