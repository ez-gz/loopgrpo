"""Tinker client for Inkling 2 Mini, with the llama.cpp client's interface.

Inkling 2 Mini is the looped model at a fixed three passes; the variable-loop
research checkpoint is not served on Tinker. Its renderer gives the same tokens
as the research checkpoint's template for our prompts, and a sampled turn has
the same block structure (checked 2026-12-07).

Three things differ from a local server and shape this client:
  - a request takes about 2.5 s whatever its size, and many run at once, so
    samples of one prompt are drawn in one request (`generate_many`) and
    scoring requests are sent together (`score_many`);
  - one scoring request returns the log-prob of every token of its input;
  - money: only the free model id is accepted unless `allow_paid` is set.

Needs the `tinker` dependency group (`uv run --group tinker ...`) and a key
from `tinker auth login`.
"""
import re
import time

from ..prompt import REASONING_EFFORT, ModelMeta
from .llamacpp import Sample, ServerError

FREE = "thinkingmachines/Inkling-2-Mini:peft:65536:free"
PASSES = 3
# The named efforts of the model's template, as the renderer's scalar.
EFFORT = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99}
MARKERS = ("thinking_tag", "end_message", "eos", "text_tag", "model_tag")


def special_splitter(names: list[str]) -> re.Pattern:
    """Matches any `<|name|>` special token, longest name first."""
    return re.compile("|".join(re.escape(f"<|{n}|>") for n in sorted(names, key=len, reverse=True)))


def encode(text: str, pattern: re.Pattern, ordinary, special) -> list[int]:
    """Token ids of text that holds special tokens written out as `<|name|>`."""
    out, at = [], 0
    for m in pattern.finditer(text):
        if m.start() > at:
            out += ordinary(text[at: m.start()])
        out.append(special(m.group()[2:-2]))
        at = m.end()
    return out + (ordinary(text[at:]) if at < len(text) else [])


class Tinker:
    def __init__(self, meta: ModelMeta, base_model: str = FREE, sampler=None,
                 allow_paid: bool = False):
        """`sampler` is a ready sampling client (a trained adapter's, say); without
        one a client for `base_model` is opened."""
        from tml_renderers import renderers

        if not base_model.endswith(":free") and not allow_paid:
            raise ServerError(f"{base_model} is a paid model: only the free model id is used "
                              "unless allow_paid is set")
        self.meta, self.model = meta, base_model
        self.tok = renderers.Inkling2().tokenizer
        self._pattern = special_splitter(self.tok.special_tokens())
        if sampler is None:
            import tinker
            sampler = tinker.ServiceClient(display_name="loopgrpo").create_sampling_client(
                base_model=base_model).result()
        self.sampler = sampler
        self.requests = 0
        self.at_once = 64  # scoring requests in flight

    def props(self) -> dict:
        import tinker
        return {"backend": "tinker", "model": self.model, "sdk": tinker.__version__,
                "passes": PASSES}

    def check_passes(self, passes: int) -> str:
        if passes != PASSES:
            raise ServerError(f"Inkling 2 Mini runs {PASSES} passes; {passes} were asked for")
        return self.model

    def marker_ids(self) -> dict[str, int]:
        return {name: self.tok.encode_special(getattr(self.meta, name)[2:-2]) for name in MARKERS}

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        """`add_special` changes nothing: the model's prompts carry no BOS."""
        return encode(text, self._pattern, self.tok.encode_ordinary, self.tok.encode_special)

    def detokenize(self, tokens: list[int]) -> str:
        return self.tok.decode(tokens) if tokens else ""

    def apply_template(self, messages: list[dict],
                       reasoning_effort: str = REASONING_EFFORT) -> str:
        """The prompt as Tinker's own renderer writes it. The renderer does not
        write a half-finished model turn, so a prefilled turn is rendered up to
        the prefill and the caller's own text is taken for the rest."""
        from tml_renderers import chat, renderers
        from tml_renderers.tinker import token_spans_to_tinker_model_input

        from .. import prompt

        prefilled = messages[-1]["role"] == "assistant"
        spans, _ = renderers.Inkling2(effort=EFFORT[reasoning_effort]).render_for_completion(
            chat.OpenAIMessage.from_openai_chat_dicts(messages[:-1] if prefilled else messages))
        theirs = self.tok.decode(token_spans_to_tinker_model_input(spans).to_ints())
        if not prefilled:
            return theirs
        ours = prompt.render(messages, self.meta, reasoning_effort=reasoning_effort)
        return theirs + ours[len(theirs):] if ours.startswith(theirs) else theirs

    def _sample(self, prompt: list[int], n: int, temperature: float, max_tokens: int,
                seed: int | None):
        from tinker import types
        self.requests += 1
        return self.sampler.sample(
            prompt=types.ModelInput.from_ints(prompt), num_samples=n,
            sampling_params=types.SamplingParams(max_tokens=max_tokens, temperature=temperature,
                                                 seed=seed))

    @staticmethod
    def _row(seq, prompt_n: int, ms: float) -> dict:
        tokens = list(seq.tokens)
        if seq.logprobs is None or len(seq.logprobs) != len(tokens):
            raise ServerError("Tinker returned no log-prob for some sampled tokens")
        return {"tokens": tokens, "logprobs": [float(x) for x in seq.logprobs],
                "finish": "limit" if seq.stop_reason == "length" else "eos",
                "prompt_n": prompt_n, "cache_n": 0, "prompt_ms": 0.0, "predicted_ms": ms}

    def generate_groups(self, prompts: list[list[int]], n: int, *, temperature: float,
                        max_tokens: int) -> list[list[dict]]:
        """`n` independent completions of each token prompt, all requests sent
        together. No seed: a seeded request is repeatable, and nothing here
        needs that."""
        t0 = time.time()
        futures = [self._sample(p, n, temperature, max_tokens, None) for p in prompts]
        out = []
        for p, f in zip(prompts, futures):
            seqs = f.result().sequences
            if len(seqs) != n:
                raise ServerError(f"asked Tinker for {n} samples, got {len(seqs)}")
            out.append([self._row(s, len(p), 1000 * (time.time() - t0)) for s in seqs])
        return out

    def generate_many(self, prompt: list[int], n: int, *, temperature: float,
                      max_tokens: int) -> list[dict]:
        return self.generate_groups([prompt], n, temperature=temperature,
                                    max_tokens=max_tokens)[0]

    def generate(self, prompt: list[int], *, temperature: float, max_tokens: int,
                 seed: int) -> dict:
        t0 = time.time()
        seq = self._sample(prompt, 1, temperature, max_tokens, seed).result().sequences[0]
        return self._row(seq, len(prompt), 1000 * (time.time() - t0))

    def score_many(self, pairs: list[tuple[list[int], list[int]]]) -> list[list[float]]:
        """For each (prefix, target): the log-prob of every target token after the
        prefix and the target tokens before it. All requests go out together."""
        from tinker import types
        out = []
        for at in range(0, len(pairs), self.at_once):
            chunk, futures = pairs[at: at + self.at_once], []
            for prefix, target in chunk:
                if not prefix:
                    raise ServerError("scoring needs a prefix: the first token has no log-prob")
                self.requests += 1
                futures.append(self.sampler.compute_logprobs(
                    types.ModelInput.from_ints(prefix + target)))
            for (prefix, target), f in zip(chunk, futures):
                lps = f.result()[len(prefix):]
                if len(lps) != len(target) or any(x is None for x in lps):
                    raise ServerError("Tinker returned no log-prob for some target tokens")
                out.append([float(x) for x in lps])
        return out

    def score(self, prefix: list[int], target: list[int]) -> list[float]:
        return self.score_many([(prefix, target)])[0]

    def sample(self, prompt: str, *, temperature: float, max_tokens: int, seed: int,
               cache_prompt: bool = True) -> Sample:
        """One completion of a text prompt, read as the answer block of a
        thinking-off turn (the llama.cpp client's `sample`). Generation is not
        stopped at a thinking block; the answer is still cut there."""
        g = self.generate(self.tokenize(prompt), temperature=temperature, max_tokens=max_tokens,
                          seed=seed)
        ids, tokens = self.marker_ids(), g["tokens"]
        bounds = {ids["thinking_tag"], ids["end_message"], ids["eos"]}
        cut = next((i for i, t in enumerate(tokens) if t in bounds), len(tokens))
        tail = tokens[cut:]
        return Sample(answer_text=self.detokenize(tokens[:cut]),
                      text=self.detokenize([t for t in tokens if not self.tok.is_special_token(t)]),
                      thought=ids["thinking_tag"] in tail, closed=bool(tail), finish=g["finish"],
                      n_tokens=len(tokens), prompt_n=g["prompt_n"], cache_n=0, prompt_ms=0.0,
                      predicted_ms=g["predicted_ms"])
