"""Chat template, the `Answer:` prefill, reasoning effort, block markers.

The model's turn is a sequence of content blocks. A no-CoT reply is one text
block; "answers, then thinks" is a text block followed by a thinking block. All
marker strings are read from the model's tokenizer config (cached by
scripts/setup.sh), never hardcoded.
"""
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from .pins import cache_dir, pins

# Sent explicitly on every request. Left out, the template defaults to 0.9 and
# the model thinks.
REASONING_EFFORT = "none"
PREFILL = "Answer:"


@dataclass(frozen=True)
class ModelMeta:
    thinking_tag: str  # opens a thinking block
    end_message: str  # closes any content block
    eos: str  # ends the model's turn
    chat_template: str
    text_tag: str  # opens a text block
    model_tag: str  # the role token before each block of the model's turn

    @property
    def cut_markers(self) -> tuple[str, ...]:
        """Anything from the first of these on is not part of the answer block."""
        return (self.end_message, self.thinking_tag, self.eos)


@lru_cache
def model_meta(meta_dir: Path | None = None) -> ModelMeta:
    d = meta_dir or cache_dir() / "model_meta" / pins()["MODEL_REV"]
    try:
        tok = json.loads((d / "tokenizer_config.json").read_text())
        template = (d / "chat_template.jinja").read_text()
    except FileNotFoundError as e:
        raise RuntimeError(f"no model metadata in {d}: run scripts/setup.sh") from e
    special = tok["extra_special_tokens"]
    return ModelMeta(thinking_tag=special["content_thinking"],
                     end_message=special["end_message"],
                     eos=tok["eos_token"], chat_template=template,
                     text_tag=special["content_text"], model_tag=special["message_model"])


class _Generation(Extension):
    """`{% generation %}`: Transformers' marker for assistant spans. A no-op here."""
    tags = frozenset({"generation"})

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_emit"), [], [], body).set_lineno(lineno)

    def _emit(self, caller):
        return caller()


def _raise(msg):
    raise ValueError(msg)


def render(messages: list[dict], meta: ModelMeta | None = None,
           reasoning_effort: str | None = REASONING_EFFORT) -> str:
    """The prompt string, rendered locally from the model's own template.

    A final assistant message is a prefill: the prompt ends right after its
    content, inside the open turn (what `continue_final_message=True` with
    `add_generation_prompt=False` does in Transformers, vLLM and SGLang).
    `reasoning_effort=None` omits the variable, to show the template default.
    """
    meta = meta or model_meta()
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                        extensions=[_Generation])
    env.globals["raise_exception"] = _raise
    kwargs = {} if reasoning_effort is None else {"reasoning_effort": reasoning_effort}
    out = env.from_string(meta.chat_template).render(messages=messages, tools=None, **kwargs)
    if messages and messages[-1]["role"] == "assistant":
        content = messages[-1]["content"]
        out = out[: out.rindex(content) + len(content)]
    return out
