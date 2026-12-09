"""Work-in-progress implementation of the DSA SM90 backward kernel.

The correctness harness in ``test_my_dsa_bwd_sm90.py`` calls
``run_backward``. Implement that function as the kernel-facing adapter while
developing the CuTe-DSL kernel.
"""

from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def run_backward(
    q: Tensor,
    kv: Tensor,
    dO: Tensor,
    lse: Tensor,
    dPsum: Tensor,
    topk_idxs: Tensor,
    topk_length: Tensor,
    softmax_scale: float,
    *,
    stream: Optional[torch.cuda.Stream] = None,
) -> tuple[Tensor, Tensor]:
    """Run the candidate backward implementation.

    Expected layouts are:

    * ``q`` and ``dO``: ``(batch, seqlen_q, num_q_heads, head_dim)``
    * ``kv``: ``(batch, seqlen_kv, num_kv_heads, head_dim)``
    * ``lse`` and ``dPsum``: ``(batch, seqlen_q, num_q_heads)``
    * ``topk_idxs``: ``(batch, seqlen_q, topk)``, local KV indices
    * ``topk_length``: ``(batch, seqlen_q)``, valid prefix length per row

    ``q`` and ``kv`` use the same head dimension. The candidate must return
    ``(dQ, dKV)`` with the same layouts as ``q`` and ``kv``. The ``stream``
    argument is supplied for implementations that launch CUDA work directly.
    """

    del q, kv, dO, lse, dPsum, topk_idxs, topk_length, softmax_scale, stream
    raise NotImplementedError(
        "Implement run_backward in my_dsa_bwd_sm90.py before running the harness"
    )


__all__ = ["run_backward"]
