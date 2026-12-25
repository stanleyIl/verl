# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""CPU tests for the FlashKL autograd wrapper.

On CPU the forward falls back to the chunked reference, so these tests cover
the chunked backward math (and the autograd wiring) without Triton.
"""

import pytest
import torch

from verl.workers.kernel.flash_kl import flash_kl_autograd


def _naive_kl(hidden_p, weight_p, hidden_q, weight_q, is_reverse=False):
    z_p = hidden_p.float() @ weight_p.float().t()
    z_q = hidden_q.float() @ weight_q.float().t()
    log_p = torch.log_softmax(z_p, dim=-1)
    log_q = torch.log_softmax(z_q, dim=-1)
    if is_reverse:
        return (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


@pytest.mark.parametrize("is_reverse", [False, True])
@pytest.mark.parametrize("chunk_size", [1, 7, 64])
def test_flash_kl_autograd_matches_naive(is_reverse, chunk_size):
    torch.manual_seed(0)
    num_tokens, dim, vocab = 5, 8, 23
    tensors = (
        torch.randn(num_tokens, dim),
        torch.randn(vocab, dim),
        torch.randn(num_tokens, dim),
        torch.randn(vocab, dim),
    )
    grad_kl = torch.randn(num_tokens)

    oracle_leaves = [t.clone().requires_grad_() for t in tensors]
    oracle_kl = _naive_kl(*oracle_leaves, is_reverse=is_reverse)
    (oracle_kl * grad_kl).sum().backward()
    oracle_grads = [t.grad for t in oracle_leaves]

    leaves = [t.clone().requires_grad_() for t in tensors]
    kl, lse_p, lse_q = flash_kl_autograd(*leaves, is_reverse=is_reverse, chunk_size=chunk_size)
    (kl * grad_kl).sum().backward()

    torch.testing.assert_close(kl, oracle_kl, atol=1e-5, rtol=1e-5)
    for got, want in zip([t.grad for t in leaves], oracle_grads, strict=True):
        torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_only_kl_is_differentiable():
    torch.manual_seed(1)
    hidden_p = torch.randn(4, 8, requires_grad=True)
    weight_p = torch.randn(11, 8, requires_grad=True)
    hidden_q = torch.randn(4, 8, requires_grad=True)
    weight_q = torch.randn(11, 8, requires_grad=True)

    kl, lse_p, lse_q = flash_kl_autograd(hidden_p, weight_p, hidden_q, weight_q)

    assert kl.requires_grad
    assert not lse_p.requires_grad
    assert not lse_q.requires_grad


def test_frozen_side_gets_no_gradient():
    torch.manual_seed(2)
    hidden_p = torch.randn(4, 8)
    weight_p = torch.randn(11, 8)
    hidden_q = torch.randn(4, 8, requires_grad=True)
    weight_q = torch.randn(11, 8, requires_grad=True)

    kl, _, _ = flash_kl_autograd(hidden_p, weight_p, hidden_q, weight_q)
    kl.sum().backward()

    assert hidden_p.grad is None and weight_p.grad is None
    assert hidden_q.grad is not None and weight_q.grad is not None
