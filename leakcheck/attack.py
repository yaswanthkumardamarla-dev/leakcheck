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
        """steps=0 is the inverter's first guess alone. (vec2text reads num_steps=0 as its default of
        1 correction step, so 0 is passed to it as None.)"""
        return vec2text.invert_embeddings(
            embeddings=embeddings.to(DEVICE),
            corrector=self.corrector,
            num_steps=steps or None,
            sequence_beam_width=beam_width if steps else 0,
        )

    @torch.no_grad()
    def invert_steps(self, embeddings: torch.Tensor, steps: int = 20, beam_width: int = 1):
        """Like invert, but yields the guesses after every step: the inverter's first guess (step 0),
        then each correction. Drives vec2text's own loop one step at a time; its hypothesis state lives
        in the inputs dict it updates in place."""
        c = self.corrector
        c.inversion_trainer.model.eval()
        c.model.eval()
        gen_kwargs = {**c.gen_kwargs, "min_length": 1, "max_length": 128}
        c.return_best_hypothesis = beam_width > 0
        frozen, ids, mask, hyp_emb = c._get_hypothesis_uncached(inputs={"frozen_embeddings": embeddings.to(DEVICE)})
        inputs = {"frozen_embeddings": frozen, "hypothesis_input_ids": ids,
                  "hypothesis_attention_mask": mask, "hypothesis_embedding": hyp_emb}
        yield 0, c.tokenizer.batch_decode(ids, skip_special_tokens=True)
        for step in range(1, steps + 1):
            ids = c.generate(inputs=inputs, generation_kwargs=gen_kwargs, num_recursive_steps=1,
                             sequence_beam_width=beam_width)
            yield step, c.tokenizer.batch_decode(ids, skip_special_tokens=True)
