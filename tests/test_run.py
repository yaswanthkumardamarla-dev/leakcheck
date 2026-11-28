import pytest
import torch

from leakcheck.run import invert_fitting_memory


class FakeInverter:
    """Runs out of memory above `fits` sentences; otherwise 'inverts' row i to str(value)."""

    def __init__(self, fits):
        self.fits, self.calls = fits, []

    def invert(self, emb, steps, beam_width):
        self.calls.append(len(emb))
        if len(emb) > self.fits:
            raise torch.OutOfMemoryError("fake")
        return [str(int(x)) for x in emb[:, 0]]


def test_splits_until_batches_fit_and_keeps_order():
    emb = torch.arange(32, dtype=torch.float32).unsqueeze(1)
    inv = FakeInverter(fits=5)
    assert invert_fitting_memory(inv, emb, steps=20, beam=4) == [str(i) for i in range(32)]
    assert max(c for c in inv.calls if c <= 5) == 4  # 32 -> 16 -> 8 -> 4
    assert inv.calls[0] == 32


def test_gives_up_when_one_sentence_does_not_fit():
    with pytest.raises(torch.OutOfMemoryError):
        invert_fitting_memory(FakeInverter(fits=0), torch.zeros(4, 1), steps=20, beam=4)
