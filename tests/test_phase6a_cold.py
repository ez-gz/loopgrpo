"""The cache-off rerun of the cut answers: what is copied, and what the client then sends."""
import json

from loopgrpo import monitorability as mon
from loopgrpo.clients.llamacpp import LlamaCpp


def test_copy_uncut_keeps_every_row_but_the_cut_answers(tmp_path):
    rows = [{"cond": c, "item_id": "a", "k": 0, "text": "é"}
            for c in ("cot", "cut25", "nocot", "cut75", "cut")]
    src, dst = tmp_path / "src.jsonl", tmp_path / "dst.jsonl"
    src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    mon.main(["copy-uncut", "--src", str(src), "--dst", str(dst)])
    kept = dst.read_text().splitlines()
    assert [json.loads(x)["cond"] for x in kept] == ["cot", "nocot"]
    assert kept[0] == src.read_text().splitlines()[0]  # byte for byte


def test_generate_sends_the_clients_cache_setting():
    sent = []

    class Spy(LlamaCpp):
        def _call(self, path, body=None, retries=3):
            sent.append(body)
            return {"tokens": [5], "completion_probabilities": [{"id": 5, "logprob": -0.1}]}

    client = Spy("http://x", meta=None)
    client.generate([1, 2], temperature=1.0, max_tokens=4, seed=0)
    client.cache_prompt = False
    client.generate([1, 2], temperature=1.0, max_tokens=4, seed=0)
    assert [b["cache_prompt"] for b in sent] == [True, False]
