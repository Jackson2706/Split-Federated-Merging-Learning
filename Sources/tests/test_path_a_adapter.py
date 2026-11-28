"""Path A adapter: identity at init, and a backward/step touches only adapter parameters."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "classification", "H-SFP"))
import torch
from models.cnn_cifar import ClientAdapter, ClientModel


def test_adapter_is_identity_at_init_and_param_count():
    a = ClientAdapter(512, 64)
    z = torch.randn(7, 512)
    assert torch.equal(a(z), z)                       # B = 0
    assert sum(p.numel() for p in a.parameters()) == 2 * 64 * 512 + 2 * 512   # A, B, LayerNorm affine


def test_creating_adapter_does_not_shift_global_rng():
    torch.manual_seed(123); ClientModel(frozen=True, split_depth=2, adapter_rank=0); r0 = torch.rand(3)
    torch.manual_seed(123); ClientModel(frozen=True, split_depth=2, adapter_rank=8); r1 = torch.rand(3)
    assert torch.equal(r0, r1)   # adapter construction leaves the global stream exactly as without it


def test_backward_changes_only_adapter_params():
    m = ClientModel(frozen=True, split_depth=2, adapter_rank=8, pretrained_stem=True)
    enc_before = {k: v.clone() for k, v in m.part.state_dict().items()}
    ad = m.adapter
    opt = torch.optim.Adam(ad.parameters(), lr=1e-2)
    x = torch.randn(4, 3, 32, 32)
    for _ in range(2):                                 # first step moves B only (B=0 => A has zero grad); second moves A too
        m.eval()
        out = m(x).flatten(1)
        loss = (out ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    assert all(p.grad is None for p in m.part.parameters())
    assert all(not p.requires_grad for p in m.part.parameters())
    assert any(p.grad is not None for p in ad.parameters())
    assert not torch.equal(ad.B.weight, torch.zeros_like(ad.B.weight))
    for k, v in m.part.state_dict().items():
        assert torch.equal(v, enc_before[k]), k       # encoder (incl. BN buffers) untouched


def test_creating_adapter_does_not_shift_cuda_rng():
    if not torch.cuda.is_available():
        return
    torch.cuda.manual_seed_all(7); ClientModel(frozen=True, split_depth=2, adapter_rank=0); r0 = torch.rand(3, device="cuda")
    torch.cuda.manual_seed_all(7); ClientModel(frozen=True, split_depth=2, adapter_rank=8); r1 = torch.rand(3, device="cuda")
    assert torch.equal(r0, r1)
