"""Checks against the real models; skipped when they aren't downloaded."""
import pytest

pytest.importorskip("leakcheck.attack")  # imports vec2text (with its Windows workaround)


@pytest.fixture(scope="module")
def models():
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from leakcheck.attack import GTREmbedder, Inverter
    try:
        return GTREmbedder(), Inverter()
    except OSError:
        pytest.skip("gtr-t5-base / vec2text models not cached")


def test_zero_steps_is_the_inverters_first_guess_not_one_correction(models):
    embedder, inverter = models
    emb = embedder.embed(["Refund of $135 issued to Rebecca Wagner on June 18, 2023."])
    steps = dict(inverter.invert_steps(emb, steps=1))
    assert inverter.invert(emb, steps=0) == steps[0]
    assert inverter.invert(emb, steps=1) == steps[1]
