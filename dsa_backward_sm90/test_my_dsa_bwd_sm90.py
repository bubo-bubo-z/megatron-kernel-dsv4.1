"""Accuracy harness for a user implementation of DSA SM90 backward.

Run on a CUDA device with::

    python dsa_backward_sm90/test_my_dsa_bwd_sm90.py

The candidate implementation is loaded from ``my_dsa_bwd_sm90.py`` and must
provide ``run_backward``. The oracle is written in ordinary PyTorch and uses
the same compact top-k representation as the SM90 kernel.
"""

from __future__ import annotations

import argparse
import importlib
from dataclasses import dataclass
from typing import Callable

import torch
from torch import Tensor


@dataclass
class Case:
    q: Tensor
    kv: Tensor
    dO: Tensor
    lse: Tensor
    dPsum: Tensor
    topk_idxs: Tensor
    topk_length: Tensor
    softmax_scale: float


def reference_backward(
    q: Tensor,
    kv: Tensor,
    dO: Tensor,
    lse: Tensor,
    dPsum: Tensor,
    topk_idxs: Tensor,
    topk_length: Tensor,
    softmax_scale: float,
) -> tuple[Tensor, Tensor]:
    """Compute sparse-attention dQ and dKV using PyTorch tensor operations."""

    batch, seqlen_q, num_q_heads, _ = q.shape
    _, seqlen_kv, num_kv_heads, _ = kv.shape
    q_per_kv = num_q_heads // num_kv_heads

    dQ = torch.zeros_like(q, dtype=torch.float32)
    dKV = torch.zeros_like(kv, dtype=torch.float32)

    for b in range(batch):
        for q_pos in range(seqlen_q):
            valid = int(topk_length[b, q_pos].item())
            if valid == 0:
                continue
            indices = topk_idxs[b, q_pos, :valid].long()
            if (indices < 0).any() or (indices >= seqlen_kv).any():
                raise ValueError("topk_idxs contains an out-of-range valid index")

            for q_head in range(num_q_heads):
                kv_head = q_head // q_per_kv
                q_row = q[b, q_pos, q_head].float()
                do_row = dO[b, q_pos, q_head].float()
                k_rows = kv[b, indices, kv_head].float()
                logits = torch.matmul(k_rows, q_row) * softmax_scale
                probs = torch.softmax(logits, dim=0)

                expected_lse = torch.logsumexp(logits, dim=0)
                if not torch.allclose(
                    lse[b, q_pos, q_head].float(),
                    expected_lse,
                    rtol=2e-3,
                    atol=2e-3,
                ):
                    raise AssertionError("provided lse does not match top-k logits")

                dP = torch.matmul(k_rows, do_row)
                delta = torch.sum(dP * probs)
                if not torch.allclose(
                    dPsum[b, q_pos, q_head].float(), delta, rtol=2e-3, atol=2e-3
                ):
                    raise AssertionError("provided dPsum does not match dO and probabilities")

                dS = probs * (dP - delta)
                dQ[b, q_pos, q_head] += softmax_scale * torch.matmul(dS, k_rows)
                for local_idx, kv_pos in enumerate(indices.tolist()):
                    dKV[b, kv_pos, kv_head] += (
                        probs[local_idx] * do_row
                        + softmax_scale * dS[local_idx] * q_row
                    )

    return dQ.to(q.dtype), dKV.to(kv.dtype)


def make_case(
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
    batch: int,
    seqlen_q: int,
    seqlen_kv: int,
    num_kv_heads: int,
    q_per_kv: int,
    head_dim: int,
    topk: int,
) -> Case:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    num_q_heads = num_kv_heads * q_per_kv

    q = torch.randn(
        batch, seqlen_q, num_q_heads, head_dim,
        device=device, dtype=dtype, generator=generator
    )
    kv = torch.randn(
        batch, seqlen_kv, num_kv_heads, head_dim,
        device=device, dtype=dtype, generator=generator
    )
    dO = torch.randn(
        batch, seqlen_q, num_q_heads, head_dim,
        device=device, dtype=dtype, generator=generator
    )

    topk_length = torch.randint(
        1, topk + 1, (batch, seqlen_q),
        device=device, generator=generator, dtype=torch.int32
    )
    topk_idxs = torch.randint(
        0, seqlen_kv, (batch, seqlen_q, topk),
        device=device, generator=generator, dtype=torch.int32
    )
    scale = head_dim**-0.5

    lse = torch.empty(
        batch, seqlen_q, num_q_heads, device=device, dtype=torch.float32
    )
    dPsum = torch.empty_like(lse)
    for b in range(batch):
        for q_pos in range(seqlen_q):
            valid = int(topk_length[b, q_pos].item())
            indices = topk_idxs[b, q_pos, :valid].long()
            for q_head in range(num_q_heads):
                kv_head = q_head // q_per_kv
                logits = (
                    torch.matmul(
                        kv[b, indices, kv_head].float(),
                        q[b, q_pos, q_head].float(),
                    )
                    * scale
                )
                probs = torch.softmax(logits, dim=0)
                lse[b, q_pos, q_head] = torch.logsumexp(logits, dim=0)
                dP = torch.matmul(
                    kv[b, indices, kv_head].float(),
                    dO[b, q_pos, q_head].float(),
                )
                dPsum[b, q_pos, q_head] = torch.sum(probs * dP)

    return Case(q, kv, dO, lse, dPsum, topk_idxs, topk_length, scale)


def compare(
    candidate: tuple[Tensor, Tensor],
    expected: tuple[Tensor, Tensor],
    *,
    rtol: float,
    atol: float,
) -> None:
    if len(candidate) != 2:
        raise AssertionError("run_backward must return exactly (dQ, dKV)")
    for name, actual, reference in zip(("dQ", "dKV"), candidate, expected):
        if actual.shape != reference.shape:
            raise AssertionError(f"{name} shape mismatch: {actual.shape} != {reference.shape}")
        if not torch.allclose(actual.float(), reference.float(), rtol=rtol, atol=atol):
            difference = (actual.float() - reference.float()).abs()
            raise AssertionError(
                f"{name} mismatch: max_abs={difference.max().item():.6e}, "
                f"max_ref={reference.float().abs().max().item():.6e}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--rtol", type=float, default=5e-2)
    parser.add_argument("--atol", type=float, default=5e-2)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("This harness requires a CUDA device")

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    device = torch.device("cuda")
    try:
        module = importlib.import_module(".my_dsa_bwd_sm90", package=__package__)
    except (ImportError, TypeError):
        module = importlib.import_module("my_dsa_bwd_sm90")
    run_backward: Callable[..., tuple[Tensor, Tensor]] = module.run_backward

    cases = [
        make_case(
            device=device, dtype=dtype, seed=args.seed,
            batch=2, seqlen_q=3, seqlen_kv=11,
            num_kv_heads=1, q_per_kv=4, head_dim=32, topk=7,
        ),
        make_case(
            device=device, dtype=dtype, seed=args.seed + 1,
            batch=1, seqlen_q=5, seqlen_kv=13,
            num_kv_heads=2, q_per_kv=2, head_dim=64, topk=9,
        ),
    ]

    for index, case in enumerate(cases):
        expected = reference_backward(
            case.q, case.kv, case.dO, case.lse, case.dPsum,
            case.topk_idxs, case.topk_length, case.softmax_scale,
        )
        actual = run_backward(
            case.q, case.kv, case.dO, case.lse, case.dPsum,
            case.topk_idxs, case.topk_length, case.softmax_scale,
        )
        compare(actual, expected, rtol=args.rtol, atol=args.atol)
        print(f"case {index}: PASS")


if __name__ == "__main__":
    main()
