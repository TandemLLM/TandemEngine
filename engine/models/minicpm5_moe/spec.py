"""MiniCPM5-MoE ServeSpec: XML-attribute + CDATA tool format, `<think>` reasoning, and side slots."""

from engine.models.adapter import EffortSpec, PromptSpec, ReasoningSpec, ServeSpec

EFFORT = EffortSpec(
    words=(
        ("off", "none"),
        ("none", "none"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "medium"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "max"),
    ),
    default="medium",
)

SERVE_SPEC = ServeSpec(
    tool_format="xml_attr",
    side_slots=True,
    reasoning=ReasoningSpec(
        opens_itself=True,
        close="\n</think>\n\n",
        effort=EFFORT,
    ),
    prompt=PromptSpec(system_first=True),
)
