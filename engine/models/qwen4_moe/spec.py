"""Qwen4-MoE ServeSpec: XML tool format, `<think>` reasoning, Qwen4 effort words, and side slots."""

from engine.models.adapter import EffortSpec, PromptSpec, ReasoningSpec, ServeSpec

# Qwen4's chat template accepts strictly `('xhigh', 'high', 'low', 'off')` and raises on `'medium'`.
EFFORT = EffortSpec(
    words=(
        ("off", "off"),
        ("none", "off"),
        ("minimal", "low"),
        ("low", "low"),
        ("medium", "high"),
        ("high", "high"),
        ("xhigh", "xhigh"),
        ("max", "xhigh"),
    ),
    default=None,
)

SERVE_SPEC = ServeSpec(
    tool_format="xml",
    side_slots=True,
    reasoning=ReasoningSpec(
        opens_itself=False,
        close="\n</think>\n\n",
        effort=EFFORT,
    ),
    prompt=PromptSpec(system_first=True),
)
