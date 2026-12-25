"""Fake vLLM: sleeps in proportion to the recipe's speed and "occupies" its memory."""

import time
from types import SimpleNamespace

from fake_scenario import profile, set_vram
from transformers import AutoTokenizer


class SamplingParams:
    def __init__(self, **kwargs):
        self.max_tokens = kwargs["max_tokens"]


class LLM:
    def __init__(self, model, **kwargs):
        self.behaviour = profile(model)
        set_vram(self.behaviour["vram_mib"])

    def get_tokenizer(self):
        return AutoTokenizer.from_pretrained("fake")

    def generate(self, prompts, sampling, use_tqdm=False):
        time.sleep(0.25 / self.behaviour["speed"])
        tokens = [0] * sampling.max_tokens
        output = SimpleNamespace(outputs=[SimpleNamespace(token_ids=tokens)])
        return [output for _ in prompts]
