"""LingSante-3.1-air-VL's serving data (ENG-603): what the server reads about its model, as the shared types.

The registry entry (`arch.py`) lands with the serving object (ENG-599) and takes `spec=SPEC`: an `arch.py` must
register a family (tests/test_adapter_guards.py `test_every_adapter_has_the_contract`), and a registered family
needs its manifest and `serve` hook, which the serving object brings.

  - Tools: the arg-key form, `<tool_call>NAME\\n<arg_key>K</arg_key>\\n<arg_value>V</arg_value>\\n</tool_call>`,
    one block a call, no wrapper around a turn's calls (the pack's chat_template.jinja).
  - Reasoning: the template opens `<think>` in the generation prompt, or writes `<think></think>` with thinking
    off, and has no effort levels. A block a budget ends closes as the template ends a finished one, with
    `</think>` (one token) and the answer straight after, in place of the shared close.
  - Prompt: the template renders a system message after the first one in place, with its own turn; the
    default (one system prompt, first) would answer such a request with a 400.
  - Side slots: lanes that take turns, each the whole window.
  - Stop ids: the server reads them from the pack's generation_config.json (156892 `<|endoftext|>` and 156895
    `<|role_end|>`, the tokenizer's eos), so they are not data here.

tests/test_lingsante_serving.py checks this against the pack's tokenizer and template.
"""

from engine.models.adapter import PromptSpec, ReasoningSpec, ServeSpec

SPEC = ServeSpec(tool_format="argkey", call_wrapper=(), side_slots=True,
                 reasoning=ReasoningSpec(close="</think>"),
                 prompt=PromptSpec(system_first=False))
