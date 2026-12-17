"""Project-local compatibility shim for vLLM 0.26.x + transformers 5.27.x multimodal processors.

vLLM calls `hf_processor(text="<|vision_start|><|image_pad|><|vision_end|>")` with `images=None`
to obtain placeholder token IDs. transformers 5.27+ raises ValueError in `validate_inputs` for that
call; this shim allows text-only placeholder calls while preserving validation when media is passed.
"""

from __future__ import annotations

try:
    from transformers.processing_utils import ProcessorMixin

    _orig_validate_inputs = getattr(ProcessorMixin, "validate_inputs", None)
    if callable(_orig_validate_inputs) and not getattr(ProcessorMixin, "_handlog_patched", False):
        def _vllm_compat_validate_inputs(
            self,
            images=None,
            text=None,
            videos=None,
            audio=None,
            **kwargs,
        ):
            # Allow vLLM's text-only placeholder tokenization calls (no media attached)
            if images is None and videos is None and audio is None and text is not None:
                return
            return _orig_validate_inputs(self, images=images, text=text, videos=videos, audio=audio, **kwargs)

        ProcessorMixin.validate_inputs = _vllm_compat_validate_inputs  # type: ignore[method-assign]
        ProcessorMixin._handlog_patched = True  # type: ignore[attr-defined]
except Exception:
    pass
