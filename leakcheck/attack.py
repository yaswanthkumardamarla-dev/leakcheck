"""The attack: vec2text (Morris et al., 2023, "Text Embeddings Reveal (Almost) As Much As Text").

An inverter model guesses text from an embedding, and a corrector repeatedly re-embeds its guess and
edits it toward the target embedding. We use the authors' pretrained models for gtr-t5-base.
"""
import sys
import types

if sys.platform == "win32" and "resource" not in sys.modules:
    # vec2text imports the Unix-only `resource` module, only to raise a core-dump limit when training.
    _stub = types.ModuleType("resource")
    _stub.RLIMIT_CORE = 0
    _stub.RLIM_INFINITY = -1
    _stub.setrlimit = lambda *args: None
    sys.modules["resource"] = _stub

import torch
import vec2text
from transformers import AutoModel, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ENCODER = "sentence-transformers/gtr-t5-base"


class GTREmbedder:
    """gtr-t5-base embeddings exactly as vec2text was trained on them: mean-pooled T5 encoder, 768 dims."""

    def __init__(self, max_length: int = 128):
        self.tokenizer = AutoTokenizer.from_pretrained(ENCODER)
        self.encoder = AutoModel.from_pretrained(ENCODER).encoder.to(DEVICE).eval()
        self.max_length = max_length

    @torch.no_grad()
    def embed(self, texts: list[str], batch_size: int = 32) -> torch.Tensor:
        out = []
        for i in range(0, len(texts), batch_size):
            batch = self.tokenizer(
                texts[i : i + batch_size],
                return_tensors="pt",
                max_length=self.max_length,
                truncation=True,
                padding="max_length",
            ).to(DEVICE)
            hidden = self.encoder(input_ids=batch.input_ids, attention_mask=batch.attention_mask).last_hidden_state
            out.append(vec2text.models.model_utils.mean_pool(hidden, batch.attention_mask))
        return torch.cat(out)


class Inverter:
    def __init__(self):
        self.corrector = vec2text.load_pretrained_corrector("gtr-base")

    @torch.no_grad()
    def invert(self, embeddings: torch.Tensor, steps: int = 20, beam_width: int = 1) -> list[str]:
        return vec2text.invert_embeddings(
            embeddings=embeddings.to(DEVICE),
            corrector=self.corrector,
            num_steps=steps,
            sequence_beam_width=beam_width,
        )
