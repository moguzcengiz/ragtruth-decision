"""Gemma 4 + Clef joint schema head: vLLM main's clef_flash.py on the Gemma 4 backbone."""
import json
import os
from pathlib import Path

import torch

from vllm.config import VllmConfig
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.gemma4_mm import (
    Gemma4DummyInputsBuilder,
    Gemma4ForConditionalGeneration,
    Gemma4MultiModalProcessor,
    Gemma4ProcessingInfo,
)
from vllm.model_executor.models.interfaces_base import default_pooling_type
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.utils.torch_utils import set_default_torch_dtype

try:  # vLLM main
    from vllm.model_executor.models.clef_joint_schema import (
        JOINT_HEAD_WEIGHTS, JointSchemaHead, JointSchemaPooler,
    )
except ImportError:  # vLLM 0.32.0
    from vllm.model_executor.models.clef_omni import (
        JOINT_HEAD_WEIGHTS, JointSchemaHead, JointSchemaPooler,
    )


class Float32JointSchemaHead(JointSchemaHead):
    # Unsloth serves the head in fp32 and keeps the (temperature-folded) logit scales fp32;
    # bf16 would move every logit by a few percent (unsloth/models/decision.py _clef_head_weights).
    def forward(self, hidden_states, lexical, schema):
        return super().forward(hidden_states.float(), lexical.float(), schema)


@default_pooling_type(tok_pooling_type="ALL")
@MULTIMODAL_REGISTRY.register_processor(
    Gemma4MultiModalProcessor, info=Gemma4ProcessingInfo, dummy_inputs=Gemma4DummyInputsBuilder
)
class Gemma4ForJointSchema(Gemma4ForConditionalGeneration):
    is_pooling_model = True

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        model_config = vllm_config.model_config
        # Head files sit next to the merged backbone; JOINT_HEAD_PATH points elsewhere
        # (e.g. the LoRA output folder when serving base + adapter).
        head_dir = os.environ.get("JOINT_HEAD_PATH") or model_config.model
        head_config = json.loads((Path(head_dir) / "joint_head_config.json").read_text())
        with set_default_torch_dtype(torch.float32):
            head = Float32JointSchemaHead(**head_config)
        self.pooler = JointSchemaPooler(head, self._embed_lexical)
        self.secondary_weights = [
            DefaultModelLoader.Source(
                model_or_path=head_dir,
                revision=None,
                prefix="pooler.head.",
                allow_patterns_overrides=[JOINT_HEAD_WEIGHTS],
            )
        ]

    def _embed_lexical(self, token_ids: torch.Tensor) -> torch.Tensor:
        # Unsloth's head reads get_output_embeddings().weight rows (tied to embed_tokens, unscaled).
        return VocabParallelEmbedding.forward(self.language_model.lm_head, token_ids)


try:  # vLLM main: Gemma 4 12B/31B (encoder-free "Unified" variant)
    from vllm.model_executor.models.gemma4_unified import (
        Gemma4UnifiedForConditionalGeneration,
        Gemma4UnifiedProcessingInfo,
    )

    @default_pooling_type(tok_pooling_type="ALL")
    @MULTIMODAL_REGISTRY.register_processor(
        Gemma4MultiModalProcessor, info=Gemma4UnifiedProcessingInfo, dummy_inputs=Gemma4DummyInputsBuilder
    )
    class Gemma4UnifiedForJointSchema(Gemma4ForJointSchema, Gemma4UnifiedForConditionalGeneration):
        # MRO: the head setup above, then the Unified backbone __init__ / weight mapper.
        pass
except ImportError:  # vLLM 0.32.0
    pass
