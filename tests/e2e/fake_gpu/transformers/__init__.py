"""Fake transformers: a model object and a tokenizer that do nothing."""

from pathlib import Path


class AutoModelForCausalLM:
    @classmethod
    def from_pretrained(cls, hf_id, **kwargs):
        return hf_id


class _Tokenizer:
    vocab_size = 32000

    def apply_chat_template(self, messages, tokenize=False):
        return " ".join(m["content"] for m in messages)

    def __call__(self, text, **kwargs):
        return {"input_ids": [1, 2, 3]}

    def decode(self, ids):
        return "word " * len(ids)

    def save_pretrained(self, path):
        Path(path, "tokenizer.json").write_text("{}")


class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, hf_id, **kwargs):
        return _Tokenizer()
