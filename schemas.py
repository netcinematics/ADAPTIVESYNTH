# core/schemas.py
from pydantic import BaseModel, Field

class Scene(BaseModel):
    scene_id: int = Field(description="Sequential 1-based scene number.")
    narration: str = Field(
        description="Spoken script for this scene only. Natural cadence, no stage directions."
    )
    visual_prompt: str = Field(
        description="Concrete visual/diagram description for this scene (subject, layout, style)."
    )
    hold_hint_seconds: int = Field(
        description="Suggested visual pacing: 3-5s for hooks/transitions, 8-15s for diagrams."
    )

class SceneManifest(BaseModel):
    title: str = Field(description="Working video title.")
    contains_synthetic_media: bool = Field(
        description="True only if visuals/voice could realistically be mistaken for real footage."
    )
    scenes: list[Scene] = Field(description="Ordered list of scenes for the video.")
