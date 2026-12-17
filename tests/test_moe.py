import pytest
import torch

from benchmarks.common import case, check, convert
from benchmarks.evaluate import load_model
from src.models.moe import MoE, PackedMoE


@pytest.fixture(autouse=True, scope="module")
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("backend", ["packed", "batched"])
@pytest.mark.parametrize(
    "n,e,k", [(1, 1, 1), (3, 7, 2), (33, 4, 4), (40, 8, 1), (65, 5, 3)]
)
@pytest.mark.parametrize("routing", ["random", "hot"])
@torch.inference_mode()
def test_equivalence(backend, n, e, k, routing):
    ref, x = case(n, e, k, 13, 31, routing=routing)
    y = convert(ref, backend)(x)
    check(y, ref(x))
    assert y[2].sum() == n * k
    if routing == "hot":
        assert y[2].tolist() == [n] * k + [0] * (e - k)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_gradient_and_noncontiguous_input(k):
    torch.manual_seed(12)
    model = MoE(8, 16, 4, k).double()
    other = PackedMoE(8, 16, 4, k).double()
    other.load_state_dict(model.state_dict())
    x = torch.randn(5, 3, 8, dtype=torch.float64).transpose(0, 1).requires_grad_()
    assert not x.is_contiguous()

    def gradients(f):
        y, aux, _ = f(x)
        assert y.shape == x.shape
        return torch.autograd.grad(
            y.square().sum() + 0.01 * aux, (x, *f.parameters()), allow_unused=True
        )

    for a, b in zip(gradients(model), gradients(other), strict=True):
        torch.testing.assert_close(a, b, rtol=1e-8, atol=1e-9)


def test_balance():
    m = MoE(2, 4, 4, 2)
    aux, counts = m.load_balancing_loss(
        torch.full((4, 4), 0.25), torch.tensor([[0, 1], [1, 2], [2, 3], [3, 0]])
    )
    assert aux == 1
    assert counts.tolist() == [2, 2, 2, 2]


@pytest.mark.parametrize("k", [-1, 0, 5])
def test_top_k(k):
    with pytest.raises(ValueError):
        MoE(4, 4, 4, k)


def test_frozen_cannot_train():
    ref, x = case(3, 3, 1, 3, 3)
    with pytest.raises(RuntimeError, match="Frozen"):
        convert(ref, "batched")(x)


@torch.inference_mode()
@pytest.mark.parametrize("name", ["moe", "dense"])
def test_checkpoint_and_causality(name):
    model, stats = load_model(name, "cpu")
    assert stats["step"] == 300
    seq = torch.randint(256, (2, 64))
    logits, _, counts = model(seq)
    seq[:, 32:] = 0
    torch.testing.assert_close(model(seq)[0][:, :32], logits[:, :32])
    if name == "moe":
        assert counts.sum(1).tolist() == [256, 256]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@torch.inference_mode()
@pytest.mark.parametrize("routing", ["random", "hot"])
def test_cuda(routing):
    ref, x = case(130, 8, 2, 256, 1024, device="cuda", routing=routing)
    check(convert(ref, "triton")(x), ref(x))
