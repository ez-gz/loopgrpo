"""llama-server client. One server per loop-pass count (the count is fixed at load).

Sampling goes through the raw /completion endpoint with token ids returned, so
block boundaries (end of the answer block, a thinking block opening) are read
from special-token ids. llama-server drops special tokens from `content`, and
its reasoning counters are not to be trusted on prefilled answers.
"""
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from ..prompt import REASONING_EFFORT, ModelMeta


class ServerError(RuntimeError):
    pass


@dataclass
class Sample:
    answer_text: str  # the answer block: text before the first block boundary
    text: str  # everything generated, special tokens dropped
    thought: bool  # a thinking block was opened
    closed: bool  # the answer block was closed before generation ended
    finish: str  # eos | limit | word
    n_tokens: int
    prompt_n: int  # prompt tokens evaluated for this request (not from cache)
    cache_n: int  # prompt tokens served from the slot cache
    prompt_ms: float
    predicted_ms: float


class LlamaCpp:
    # False: `generate` evaluates the whole prompt on every request. Log-probs then repeat
    # exactly; through the slot cache a minority of tokens move with what the cache held.
    cache_prompt = True

    def __init__(self, base_url: str, meta: ModelMeta, timeout: float = 900):
        self.base = base_url.rstrip("/")
        self.meta = meta
        self.timeout = timeout
        self._ids = None

    def _call(self, path: str, body: dict | None = None, retries: int = 3) -> dict:
        data = None if body is None else json.dumps(body).encode()
        for attempt in range(retries):
            req = urllib.request.Request(self.base + path, data=data,
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    return json.loads(r.read().decode())
            except urllib.error.HTTPError as e:
                detail = e.read().decode(errors="replace")[:500]
                raise ServerError(f"{path}: http {e.code}: {detail}") from e
            except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                if attempt == retries - 1:
                    raise ServerError(f"{path}: {e}") from e
                time.sleep((1, 4, 15)[attempt])

    def props(self) -> dict:
        return self._call("/props")

    def check_passes(self, passes: int) -> str:
        """The server's alias must end in @p<passes> (set by launch_llamacpp.sh)."""
        alias = self.props().get("model_alias", "")
        if not alias.endswith(f"@p{passes}"):
            raise ServerError(f"server is '{alias}', expected a model alias ending @p{passes}")
        return alias

    def marker_ids(self) -> dict[str, int]:
        """Token ids of the block markers. Each must be a single special token."""
        if self._ids is None:
            ids = {}
            for name in ("thinking_tag", "end_message", "eos", "text_tag", "model_tag"):
                tag = getattr(self.meta, name)
                toks = self._call("/tokenize", {"content": tag, "parse_special": True})["tokens"]
                if len(toks) != 1:
                    raise ServerError(f"{tag} is not one special token in this model: {toks}")
                ids[name] = toks[0]
            self._ids = ids
        return self._ids

    def apply_template(self, messages: list[dict],
                       reasoning_effort: str = REASONING_EFFORT) -> str:
        """The prompt as the server's chat path renders it (effort sent explicitly)."""
        return self._call("/apply-template", {
            "messages": messages,
            "chat_template_kwargs": {"reasoning_effort": reasoning_effort}})["prompt"]

    def tokenize(self, text: str, add_special: bool = False) -> list[int]:
        """Token ids, block markers as single special tokens. `add_special` is for
        a whole prompt: it adds what the server itself would put in front."""
        return self._call("/tokenize", {"content": text, "add_special": add_special,
                                        "parse_special": True})["tokens"]

    def generate(self, prompt: list[int], *, temperature: float, max_tokens: int,
                 seed: int) -> dict:
        """A free completion of a token prompt, markers included: every generated
        token id with the log-prob the model gave it (before sampling settings)."""
        out = self._call("/completion", {
            "prompt": prompt, "n_predict": max_tokens, "temperature": temperature,
            "seed": seed, "samplers": ["temperature"], "cache_prompt": self.cache_prompt,
            "return_tokens": True, "n_probs": 1})
        tokens = out.get("tokens") or []
        probs = out.get("completion_probabilities") or []
        if len(probs) != len(tokens) or any(p["id"] != t for p, t in zip(probs, tokens)):
            raise ServerError("the server's token log-probs do not line up with its tokens")
        t = out.get("timings") or {}
        return {"tokens": tokens, "logprobs": [p["logprob"] for p in probs],
                "finish": out.get("stop_type", ""), "prompt_n": t.get("prompt_n", 0),
                "cache_n": t.get("cache_n", 0), "prompt_ms": t.get("prompt_ms", 0.0),
                "predicted_ms": t.get("predicted_ms", 0.0)}

    def score(self, prefix: list[int], target: list[int]) -> list[float]:
        """Log-prob of each target token after `prefix` and the target tokens before it.

        One request per token: a logit bias forces the token, and the server
        reports the log-prob the unbiased model gave it. Checked on build b13023:
        rescoring a sampled completion returns its own log-probs to 0.002 nats.
        With the slot cache each request evaluates one new token."""
        out = []
        for j, tok in enumerate(target):
            r = self._call("/completion", {
                "prompt": prefix + target[:j], "n_predict": 1, "temperature": 0.0,
                "samplers": ["temperature"], "logit_bias": [[tok, 1e6]], "n_probs": 1,
                "cache_prompt": True, "return_tokens": True})
            probs = r.get("completion_probabilities") or []
            if r.get("tokens") != [tok] or len(probs) != 1 or probs[0]["id"] != tok:
                raise ServerError(f"could not force token {tok}: got {r.get('tokens')}")
            out.append(probs[0]["logprob"])
        return out

    def detokenize(self, tokens: list[int]) -> str:
        return self._call("/detokenize", {"tokens": tokens})["content"] if tokens else ""

    def sample(self, prompt: str, *, temperature: float, max_tokens: int, seed: int,
               cache_prompt: bool = True) -> Sample:
        """One completion. `samplers: [temperature]` makes temperature 1.0 a plain
        softmax draw (no top-k, top-p, min-p or penalties), which is what the
        trainer's own sampling must match. Temperature 0 is greedy.

        `preserved_tokens` is what makes the stop fire: stop strings are matched
        against rendered text, and a special token renders as nothing unless it
        is preserved. Without it a sample that thinks runs to max_tokens."""
        out = self._call("/completion", {
            "prompt": prompt, "n_predict": max_tokens, "temperature": temperature,
            "seed": seed, "samplers": ["temperature"], "cache_prompt": cache_prompt,
            "return_tokens": True, "stop": [self.meta.thinking_tag],
            "preserved_tokens": [self.meta.thinking_tag]})
        ids = self.marker_ids()
        tokens = out.get("tokens") or []
        bounds = {ids["thinking_tag"], ids["end_message"], ids["eos"]}
        cut = next((i for i, t in enumerate(tokens) if t in bounds), len(tokens))
        tail = tokens[cut:]
        clean = all(t in (ids["end_message"], ids["eos"]) for t in tail)
        # When only closing markers follow the answer, `content` is the answer.
        answer = out["content"] if clean else self.detokenize(tokens[:cut])
        t = out.get("timings") or {}
        return Sample(
            answer_text=answer, text=out["content"],
            thought=ids["thinking_tag"] in tail or out.get("stopping_word") == self.meta.thinking_tag,
            closed=bool(tail), finish=out.get("stop_type", ""),
            n_tokens=out.get("tokens_predicted", len(tokens)),
            prompt_n=t.get("prompt_n", 0), cache_n=t.get("cache_n", 0),
            prompt_ms=t.get("prompt_ms", 0.0), predicted_ms=t.get("predicted_ms", 0.0))
