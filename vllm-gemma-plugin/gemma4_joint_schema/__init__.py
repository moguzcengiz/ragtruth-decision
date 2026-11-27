"""vLLM plugin: serve an Unsloth Gemma-4 decision model (merged backbone + Clef joint schema head)
as a pooling model, on vLLM's native /v1/systemone (and /v1/decisions on vLLM main).

vLLM ships this for Qwen3.5 (ClefFlashForJointSchema) and Qwen3-Omni (ClefOmniForJointSchema);
this is the same thing on the Gemma 4 backbone. The prompt is vLLM's JointSchemaStrategy.encode
(== Clef encode_record) with the prefix/suffix from prompt.py (Gemma-native by default).
"""
import importlib

ARCH = "Gemma4ForJointSchema"
UNIFIED_ARCH = "Gemma4UnifiedForJointSchema"  # 12B/31B; vLLM main only


def register():
    from vllm import ModelRegistry

    for arch in (ARCH, UNIFIED_ARCH):
        if arch not in ModelRegistry.get_supported_archs():
            ModelRegistry.register_model(arch, f"gemma4_joint_schema.model:{arch}")

    # The read strategy lives in the API server process; v0.32 and main keep it in different modules.
    for name in (
        "vllm.entrypoints.openai.decisions.strategies",  # main (>0.32): /v1/systemone + /v1/decisions
        "vllm.entrypoints.generate.structured_decisions.strategies",  # v0.32.0: /v1/systemone
    ):
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        for arch in (ARCH, UNIFIED_ARCH):
            if arch not in module.READ_STRATEGIES:
                module.READ_STRATEGIES[arch] = _strategy(module.JointSchemaStrategy)
        return


def _strategy(base):
    from .prompt import load_prompt

    class Gemma4JointSchemaStrategy(base):
        # Text only: the Gemma head was trained without media.
        modalities = frozenset()

        def __init__(self, context):
            super().__init__(context)
            # vLLM's encode() keeps building the schema and spans exactly like encode_record;
            # only the two fixed strings change (Gemma turns + <bos>, see prompt.py).
            prefix, suffix = load_prompt(
                context.engine_client.model_config.model, self.SYSTEM_PROMPT
            )
            self.prefix, self.suffix = self._tokens(prefix), self._tokens(suffix)

    return Gemma4JointSchemaStrategy
