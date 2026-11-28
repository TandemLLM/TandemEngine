"""Inkling 2 ServeSpec (tool format, reasoning format, effort levels, side slots)."""

from engine.models.adapter import EffortSpec, PromptSpec, ReasoningSpec, ServeSpec

EFFORT = EffortSpec(
    words=(
        ("none", "none"),
        ("minimal", "minimal"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ),
    default="medium",
)

SERVE_SPEC = ServeSpec(
    tool_format="channel_json",
    side_slots=True,
    reasoning=ReasoningSpec(
        opens_itself=True,
        close="</think>",
        effort=EFFORT,
    ),
    prompt=PromptSpec(system_first=True),
)
