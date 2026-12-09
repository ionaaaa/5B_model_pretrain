"""Registry for the variable-length REVE-FBMAE model variants.

Imports are deliberately lazy so schema/index utilities can run without importing
PyTorch or constructing a model.
"""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    name: str
    module: str
    class_name: str
    display_name: str
    learnable_query: bool
    auxiliary_query_losses: bool
    hf_export_compatible: bool
    expected_encoder_tensors: int
    description: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "reve_varlen_learnable_query": ModelSpec(
        name="reve_varlen_learnable_query",
        module="dual_head_mae_varlen",
        class_name="HybridDualHeadMAE",
        display_name="REVE-Base HybridDualHead VarLen (learnable query)",
        learnable_query=True,
        auxiliary_query_losses=True,
        hf_export_compatible=True,
        expected_encoder_tensors=140,
        description="Original paired pipeline with cls_query_token auxiliary reconstruction.",
    ),
    "reve_varlen_wo_learnable_query": ModelSpec(
        name="reve_varlen_wo_learnable_query",
        module="dual_head_mae_varlen_wo_learnable_query",
        class_name="HybridDualHeadMAE",
        display_name="REVE-Base HybridDualHead VarLen (without learnable query)",
        learnable_query=False,
        auxiliary_query_losses=False,
        hf_export_compatible=False,
        expected_encoder_tensors=139,
        description="Single-path encoder with waveform and bandpower reconstruction only.",
    ),
}

DEFAULT_MODEL_NAME = "reve_varlen_wo_learnable_query"


def model_names() -> tuple[str, ...]:
    return tuple(MODEL_REGISTRY)


def get_model_spec(name: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[name]
    except KeyError as exc:
        raise ValueError(f"Unknown model {name!r}; choose one of {model_names()}") from exc


def get_model_class(name: str) -> type:
    spec = get_model_spec(name)
    module = import_module(spec.module)
    return getattr(module, spec.class_name)


def build_model(name: str, config: Any):
    return get_model_class(name)(config)
