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
"""GPU tests for the FlashKL autograd wrapper (Triton forward + chunked backward)."""

import pytest
import torch

from verl.workers.kernel.flash_kl import flash_kl_autograd

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="A CUDA GPU is required",
)


def _naive_kl(hidden_p, weight_p, hidden_q, weight_q, is_reverse=False):
    z_p = hidden_p.float() @ weight_p.float().t()
    z_q = hidden_q.float() @ weight_q.float().t()
    log_p = torch.log_softmax(z_p, dim=-1)
    log_q = torch.log_softmax(z_q, dim=-1)
    if is_reverse:
        return (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    return (log_p.exp() * (log_p - log_q)).sum(dim=-1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_reverse", [False, True])
def test_flash_kl_autograd_matches_naive(dtype, is_reverse):
    pytest.importorskip("triton")
    torch.manual_seed(0)
    device = "cuda"
    num_tokens, dim, vocab = 7, 32, 131  # vocab is not a multiple of BLOCK_V
    tensors = (
        torch.randn(num_tokens, dim, device=device).to(dtype),
        torch.randn(vocab, dim, device=device).to(dtype),
        torch.randn(num_tokens, dim, device=device).to(dtype),
        torch.randn(vocab, dim, device=device).to(dtype),
    )
    grad_kl = torch.randn(num_tokens, device=device)
    tol = 1e-2 if dtype == torch.float32 else 5e-2

    oracle_leaves = [t.clone().requires_grad_() for t in tensors]
    oracle_kl = _naive_kl(*oracle_leaves, is_reverse=is_reverse)
    (oracle_kl * grad_kl).sum().backward()
    oracle_grads = [t.grad for t in oracle_leaves]

    leaves = [t.clone().requires_grad_() for t in tensors]
    kl, lse_p, lse_q = flash_kl_autograd(*leaves, is_reverse=is_reverse, chunk_size=17)
    (kl * grad_kl).sum().backward()

    torch.testing.assert_close(kl, oracle_kl, atol=tol, rtol=tol)
    for got, want in zip([t.grad for t in leaves], oracle_grads, strict=True):
        torch.testing.assert_close(got, want, atol=tol, rtol=tol)


def test_autograd_forward_matches_inference_kernel():
    pytest.importorskip("triton")
    from verl.workers.kernel.flash_kl.triton import flash_kl

    torch.manual_seed(1)
    device = "cuda"
    hidden_p = torch.randn(5, 16, device=device)
    weight_p = torch.randn(37, 16, device=device)
    hidden_q = torch.randn(5, 16, device=device)
    weight_q = torch.randn(37, 16, device=device)

    kl, lse_p, lse_q = flash_kl_autograd(hidden_p, weight_p, hidden_q, weight_q)
    ref_kl, ref_lse_p, ref_lse_q = flash_kl(hidden_p, weight_p, hidden_q, weight_q)

    torch.testing.assert_close(kl, ref_kl)
    torch.testing.assert_close(lse_p, ref_lse_p)
    torch.testing.assert_close(lse_q, ref_lse_q)
