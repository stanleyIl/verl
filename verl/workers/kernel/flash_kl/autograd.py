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
"""Autograd wrapper for FlashKL.

``flash_kl`` only runs inference. This module keeps the same memory-efficient
forward and adds a custom :class:`torch.autograd.Function` whose backward
streams the vocabulary in chunks, so gradients with respect to hidden states
and projection weights never require materializing the full
``[num_tokens, vocab_size]`` logits either.

For ``p = softmax(z_p)`` and ``q = softmax(z_q)``::

    d KL(P || Q) / d z_p = p * (log p - log q - KL(P || Q))
    d KL(P || Q) / d z_q = q - p

and ``KL(Q || P)`` is the same with ``p`` and ``q`` swapped. The hidden-state
and weight gradients are then plain matrix products with the logit gradients.
"""

import torch

from .reference import flash_kl_reference
from .triton import HAVE_TRITON
from .triton import flash_kl as _flash_kl_triton

__all__ = ["flash_kl_autograd"]


def _forward(hidden_p, weight_p, hidden_q, weight_q, is_reverse):
    if hidden_p.is_cuda and HAVE_TRITON:
        return _flash_kl_triton(hidden_p, weight_p, hidden_q, weight_q, is_reverse=is_reverse)
    return flash_kl_reference(hidden_p, weight_p, hidden_q, weight_q, is_reverse=is_reverse)


def _backward(
    hidden_p,
    weight_p,
    hidden_q,
    weight_q,
    lse_p,
    lse_q,
    kl,
    grad_kl,
    is_reverse,
    chunk_size,
):
    """Chunked backward pass over the vocabulary dimension.

    Args:
        hidden_p: ``[num_tokens, hidden]`` hidden states of distribution ``P``.
        weight_p: ``[vocab_size, hidden]`` projection weights of ``P``.
        hidden_q: ``[num_tokens, hidden]`` hidden states of distribution ``Q``.
        weight_q: ``[vocab_size, hidden]`` projection weights of ``Q``.
        lse_p: ``[num_tokens]`` log-sum-exp of ``z_p`` from the forward pass.
        lse_q: ``[num_tokens]`` log-sum-exp of ``z_q`` from the forward pass.
        kl: ``[num_tokens]`` per-token KL from the forward pass.
        grad_kl: ``[num_tokens]`` upstream gradient of the per-token KL.
        is_reverse: whether the forward computed ``KL(Q || P)``.
        chunk_size: number of vocabulary entries processed per chunk.

    Returns:
        Gradients with respect to ``(hidden_p, weight_p, hidden_q, weight_q)``,
        cast to the dtype of the corresponding input.
    """
    dtype = hidden_p.dtype
    device = hidden_p.device
    num_tokens = hidden_p.shape[0]
    vocab_size = weight_p.shape[0]

    hp = hidden_p.float()
    hq = hidden_q.float()
    lse_p_col = lse_p.float().unsqueeze(1)
    lse_q_col = lse_q.float().unsqueeze(1)
    kl_col = kl.float().unsqueeze(1)
    grad_col = grad_kl.float().unsqueeze(1)

    grad_hidden_p = torch.zeros(num_tokens, hidden_p.shape[1], device=device, dtype=torch.float32)
    grad_hidden_q = torch.zeros(num_tokens, hidden_q.shape[1], device=device, dtype=torch.float32)
    grad_weight_p = torch.zeros(vocab_size, weight_p.shape[1], device=device, dtype=torch.float32)
    grad_weight_q = torch.zeros(vocab_size, weight_q.shape[1], device=device, dtype=torch.float32)

    for start in range(0, vocab_size, chunk_size):
        end = min(start + chunk_size, vocab_size)
        wp = weight_p[start:end].float()
        wq = weight_q[start:end].float()
        log_p = hp @ wp.t() - lse_p_col
        log_q = hq @ wq.t() - lse_q_col
        p = log_p.exp()
        q = log_q.exp()
        if is_reverse:
            dz_q = q * (log_q - log_p - kl_col) * grad_col
            dz_p = (p - q) * grad_col
        else:
            dz_p = p * (log_p - log_q - kl_col) * grad_col
            dz_q = (q - p) * grad_col
        grad_hidden_p += dz_p @ wp
        grad_hidden_q += dz_q @ wq
        grad_weight_p[start:end] = dz_p.t() @ hp
        grad_weight_q[start:end] = dz_q.t() @ hq

    return (
        grad_hidden_p.to(dtype),
        grad_weight_p.to(dtype),
        grad_hidden_q.to(dtype),
        grad_weight_q.to(dtype),
    )


class _FlashKLFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_p, weight_p, hidden_q, weight_q, is_reverse, chunk_size):
        kl, lse_p, lse_q = _forward(hidden_p, weight_p, hidden_q, weight_q, is_reverse)
        ctx.save_for_backward(hidden_p, weight_p, hidden_q, weight_q, lse_p, lse_q, kl)
        ctx.is_reverse = is_reverse
        ctx.chunk_size = chunk_size
        ctx.mark_non_differentiable(lse_p, lse_q)
        return kl, lse_p, lse_q

    @staticmethod
    def backward(ctx, grad_kl, grad_lse_p, grad_lse_q):
        if grad_kl is None:
            return None, None, None, None, None, None
        hidden_p, weight_p, hidden_q, weight_q, lse_p, lse_q, kl = ctx.saved_tensors
        grads = _backward(
            hidden_p,
            weight_p,
            hidden_q,
            weight_q,
            lse_p,
            lse_q,
            kl,
            grad_kl,
            ctx.is_reverse,
            ctx.chunk_size,
        )
        return (*grads, None, None)


def flash_kl_autograd(
    hidden_p: torch.Tensor,
    weight_p: torch.Tensor,
    hidden_q: torch.Tensor,
    weight_q: torch.Tensor,
    is_reverse: bool = False,
    chunk_size: int = 1024,
):
    """FlashKL with autograd support.

    Args:
        hidden_p: ``[num_tokens, hidden]`` hidden states of distribution ``P``.
        weight_p: ``[vocab_size, hidden]`` projection weights of distribution ``P``.
        hidden_q: ``[num_tokens, hidden]`` hidden states of distribution ``Q``.
        weight_q: ``[vocab_size, hidden]`` projection weights of distribution ``Q``.
        is_reverse: if True, compute ``KL(Q || P)`` instead of ``KL(P || Q)``.
        chunk_size: number of vocabulary entries processed per chunk in backward.
            Scratch memory is ``O(num_tokens * chunk_size)``.

    Returns:
        ``(kl, lse_p, lse_q)``, each a float32 tensor of shape ``[num_tokens]``.
        Only ``kl`` is differentiable; ``lse_p`` and ``lse_q`` are returned as
        detached tensors.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    return _FlashKLFunction.apply(hidden_p, weight_p, hidden_q, weight_q, is_reverse, chunk_size)
