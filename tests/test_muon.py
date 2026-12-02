"""Tests for the hybrid Muon + AdamW optimizer."""

import pytest
import torch
from torch import nn

from torchobs.benchmark import get_optimizer_class
from torchobs.optimizers import Muon, split_muon_params


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(50, 16)
        self.conv = nn.Conv1d(16, 16, 3, padding=1)
        self.hidden = nn.Linear(16, 32)
        self.norm = nn.LayerNorm(32)
        self.head = nn.Linear(32, 50)

    def forward(self, x):
        h = self.embed(x).transpose(1, 2)
        h = self.conv(h).transpose(1, 2)
        return self.head(self.norm(torch.relu(self.hidden(h))))


def test_split_rule():
    m = TinyLM()
    muon, adamw = split_muon_params(m)
    muon_ids = {id(p) for p in muon}
    assert muon_ids == {id(m.conv.weight), id(m.hidden.weight)}
    assert {id(p) for p in adamw} == {id(p) for p in m.parameters()} - muon_ids


def test_name_lookup_prefers_hybrid():
    assert get_optimizer_class("Muon") is Muon
    assert get_optimizer_class("AdamW") is torch.optim.AdamW


@pytest.mark.skipif(not hasattr(torch.optim, "Muon"), reason="torch.optim.Muon not available")
def test_muon_part_matches_torch_muon():
    torch.manual_seed(0)
    w1 = nn.Parameter(torch.randn(32, 16))
    w2 = nn.Parameter(w1.detach().clone())
    ours = Muon([{"params": [w1], "use_muon": True}], lr=1e-2, weight_decay=0.1)
    ref = torch.optim.Muon([w2], lr=1e-2, weight_decay=0.1, adjust_lr_fn="match_rms_adamw")
    for _ in range(5):
        g = torch.randn(32, 16)
        w1.grad, w2.grad = g.clone(), g.clone()
        ours.step()
        ref.step()
    assert torch.allclose(w1, w2, atol=1e-6)


def test_adamw_part_matches_torch_adamw():
    torch.manual_seed(0)
    b1 = nn.Parameter(torch.randn(10))
    b2 = nn.Parameter(b1.detach().clone())
    ours = Muon([{"params": [b1], "use_muon": False}], lr=1e-2, weight_decay=0.1,
                adamw_betas=(0.9, 0.95), adamw_eps=1e-8)
    ref = torch.optim.AdamW([b2], lr=1e-2, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8)
    for _ in range(5):
        g = torch.randn(10)
        b1.grad, b2.grad = g.clone(), g.clone()
        ours.step()
        ref.step()
    assert torch.allclose(b1, b2, atol=1e-6)


def test_trains_model_with_conv_and_embedding():
    torch.manual_seed(0)
    m = TinyLM()
    opt = Muon(Muon.param_groups_from_model(m), lr=3e-3, weight_decay=0.0)
    x = torch.randint(0, 50, (8, 12))
    losses = []
    for _ in range(60):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(m(x).reshape(-1, 50), x.reshape(-1))
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.5 * losses[0]


def test_plain_param_list_is_split_by_ndim():
    m = TinyLM()
    opt = Muon(m.parameters())
    kinds = {g["use_muon"]: len(g["params"]) for g in opt.param_groups}
    n_matrix = sum(1 for p in m.parameters() if p.ndim >= 2)
    assert kinds[True] == n_matrix


def test_state_dict_roundtrip():
    m = TinyLM()
    opt = Muon(Muon.param_groups_from_model(m))
    x = torch.randint(0, 50, (2, 5))
    m(x).sum().backward()
    opt.step()
    opt2 = Muon(Muon.param_groups_from_model(m))
    opt2.load_state_dict(opt.state_dict())
    assert [g["use_muon"] for g in opt2.param_groups] == [g["use_muon"] for g in opt.param_groups]
