import math

import pytest
import torch

from leakcheck import defenses
from leakcheck.utility import Benchmark, ndcg_at_10


@pytest.fixture
def emb():
    return torch.randn(200, 768, generator=torch.Generator().manual_seed(0)) * 0.04


def test_none_is_identity(emb):
    assert defenses.apply("none", emb) is emb


def test_noise_level_is_relative_to_the_signal(emb):
    for level in (0.1, 1.0):
        diff = defenses.apply(f"noise:{level}", emb) - emb
        ratio = diff.pow(2).mean().sqrt() / emb.pow(2).mean().sqrt()
        assert ratio.item() == pytest.approx(level, rel=0.05)


def test_noise_is_seeded(emb):
    assert torch.equal(defenses.apply("noise:0.5", emb, seed=1), defenses.apply("noise:0.5", emb, seed=1))
    assert not torch.equal(defenses.apply("noise:0.5", emb, seed=1), defenses.apply("noise:0.5", emb, seed=2))


@pytest.mark.parametrize("bits", [8, 4])
def test_quantize_uses_at_most_2_to_the_bits_levels_per_dimension(emb, bits):
    q = defenses.apply(f"int{bits}", emb)
    for dim in range(0, 768, 97):
        assert len(torch.unique(q[:, dim])) <= 2**bits
    step = (emb.max(0).values - emb.min(0).values) / (2**bits - 1)
    assert ((q - emb).abs() <= step / 2 + 1e-7).all()


def test_more_bits_lose_less(emb):
    err = lambda spec: (defenses.apply(spec, emb) - emb).pow(2).mean().item()
    assert err("int8") < err("int4") < err("binary")


def test_binary_keeps_only_signs(emb):
    b = defenses.apply("binary", emb)
    assert torch.equal(torch.sign(b), torch.sign(emb))
    for dim in range(0, 768, 97):
        assert len(torch.unique(b[:, dim].abs())) == 1


def test_unknown_defense():
    with pytest.raises(ValueError, match="unknown defense"):
        defenses.apply("rot13", torch.zeros(2, 2))


def test_ndcg_perfect_and_imperfect():
    bench = Benchmark(doc_ids=["a", "b", "c"], doc_texts=[""] * 3, query_ids=["q1", "q2"], query_texts=["", ""],
                      qrels={"q1": {"a": 1}, "q2": {"c": 1}})
    docs = torch.eye(3)
    perfect = torch.tensor([[1.0, 0, 0], [0, 0, 1.0]])
    assert ndcg_at_10(perfect, docs, bench) == pytest.approx(1.0)
    # q2 ranks c second (behind b): DCG 1/log2(3)
    second = torch.tensor([[1.0, 0, 0], [0, 1.0, 0.5]])
    assert ndcg_at_10(second, docs, bench) == pytest.approx((1 + 1 / math.log2(3)) / 2)
