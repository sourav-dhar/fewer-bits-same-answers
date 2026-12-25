"""Run one recipe with llm-compressor and save a compressed-tensors checkpoint.

Given a model id and a :class:`~qgate.registry.RecipeSpec`, this module builds the
matching llm-compressor modifier (a plain ``QuantizationModifier`` for FP8 and NVFP4, a
``GPTQModifier`` for GPTQ, an ``AWQModifier`` for AWQ), loads a calibration slice of
UltraChat when the scheme needs it, runs ``oneshot``, and writes a Hugging Face
compressed-tensors checkpoint that vLLM loads directly.

Every heavy import (torch, transformers, datasets, llmcompressor) is inside the function,
so the config layer and its tests import this module without pulling in the GPU stack.

No secret is read here. ``HF_TOKEN`` is picked up by ``transformers`` and ``datasets``
from the environment on their own; we never read or log it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .registry import RecipeSpec


@dataclass
class QuantizeResult:
    """Where the checkpoint landed and how it was produced."""

    checkpoint_dir: str
    recipe_name: str
    scheme: str
    calibrated: bool
    num_calibration_samples: int


def _build_modifier(recipe: RecipeSpec):
    """Construct the llm-compressor modifier for a recipe.

    The three methods map to three modifier classes. The ``scheme`` string (for example
    "FP8", "W4A16", "NVFP4") is an llm-compressor preset that fills in the bit width,
    element type, and strategy; ``group_size`` refines the weight-only presets.
    """

    from llmcompressor.modifiers.quantization import GPTQModifier, QuantizationModifier

    common: dict = dict(targets=list(recipe.targets), ignore=list(recipe.ignore))
    scheme = _scheme(recipe)
    if isinstance(scheme, str):
        common["scheme"] = scheme
    else:
        common = dict(config_groups={"group_0": scheme}, ignore=list(recipe.ignore))

    if recipe.method == "gptq":
        if recipe.dampening_frac is not None:
            common["dampening_frac"] = recipe.dampening_frac
        return GPTQModifier(**common)

    if recipe.method == "awq":
        # AWQ only rescales channels; a quantization modifier must follow it.
        from llmcompressor.modifiers.transform.awq import AWQModifier

        return [AWQModifier(), QuantizationModifier(**common)]

    if recipe.method == "quantization":
        return QuantizationModifier(**common)

    raise ValueError(
        f"unknown recipe method {recipe.method!r}; expected one of quantization, gptq, awq"
    )


def _scheme(recipe: RecipeSpec):
    """Return the preset name, or a preset scheme with the recipe's ``group_size``.

    A string is returned when the recipe does not set ``group_size``.
    """

    if recipe.group_size is None:
        return recipe.scheme

    from compressed_tensors.quantization import preset_name_to_scheme

    scheme = preset_name_to_scheme(recipe.scheme, list(recipe.targets))
    scheme.weights.group_size = recipe.group_size
    if scheme.input_activations is not None and scheme.input_activations.group_size is not None:
        scheme.input_activations.group_size = recipe.group_size
    return scheme


def _load_calibration(recipe: RecipeSpec, tokenizer):
    """Load and tokenize a UltraChat calibration slice for a recipe.

    Returns a Hugging Face ``Dataset`` of tokenized rows, ready for ``oneshot``. Only
    called when the recipe's scheme needs calibration.
    """

    from datasets import load_dataset

    n = recipe.calibration.num_samples
    max_len = recipe.calibration.max_seq_length

    ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
    ds = ds.shuffle(seed=42).select(range(min(n, len(ds))))

    def to_text(example):
        return {"text": tokenizer.apply_chat_template(example["messages"], tokenize=False)}

    def tokenize(example):
        return tokenizer(
            example["text"],
            padding=False,
            max_length=max_len,
            truncation=True,
            add_special_tokens=False,
        )

    ds = ds.map(to_text)
    ds = ds.map(tokenize, remove_columns=ds.column_names)
    return ds


def quantize_model(
    hf_id: str,
    recipe: RecipeSpec,
    output_dir: str | Path,
    device_map: str = "auto",
) -> QuantizeResult:
    """Quantize ``hf_id`` with ``recipe`` and save the checkpoint under ``output_dir``.

    Parameters
    ----------
    hf_id:
        Hugging Face model id, for example ``meta-llama/Llama-3.1-8B-Instruct``.
    recipe:
        The recipe to apply.
    output_dir:
        Directory to write the compressed-tensors checkpoint into.
    device_map:
        Passed to ``from_pretrained``. ``"auto"`` shards a large model across visible GPUs.
    """

    from llmcompressor import oneshot
    from transformers import AutoModelForCausalLM, AutoTokenizer

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModelForCausalLM.from_pretrained(
        hf_id,
        dtype="auto",
        device_map=device_map,
    )
    tokenizer = AutoTokenizer.from_pretrained(hf_id)

    modifier = _build_modifier(recipe)

    oneshot_kwargs = dict(
        model=model,
        recipe=modifier,
        output_dir=str(output_dir),
    )

    calibrated = False
    if recipe.needs_calibration:
        dataset = _load_calibration(recipe, tokenizer)
        oneshot_kwargs.update(
            dataset=dataset,
            num_calibration_samples=recipe.calibration.num_samples,
            max_seq_length=recipe.calibration.max_seq_length,
        )
        calibrated = True

    oneshot(**oneshot_kwargs)

    # oneshot writes the model; make sure the tokenizer travels with it.
    tokenizer.save_pretrained(str(output_dir))

    return QuantizeResult(
        checkpoint_dir=str(output_dir),
        recipe_name=recipe.name,
        scheme=recipe.scheme,
        calibrated=calibrated,
        num_calibration_samples=recipe.calibration.num_samples if calibrated else 0,
    )
