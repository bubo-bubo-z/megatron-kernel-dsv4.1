"""Exact-ABI fixtures, independent FP32 oracle, and original CuTe launcher."""

from dataclasses import dataclass
import importlib
import math

import torch


@dataclass(frozen=True)
class Case:
    name: str
    batch: int = 1
    sq: int = 3
    sk: int = 73
    heads: int = 64
    kv_heads: int = 1
    dim: int = 512
    dv: int = 512
    topk: int = 64
    pattern: str = "random"
    lengths: bool = True
    scale: float | None = None
    cli: bool = False
    seed: int = 123


CASES = [
    Case("baseline"),
    Case("unequal_kv", dim=576),
    Case("batch", batch=2),
    Case("heads32", heads=32),
    Case("head_tiles", heads=128),
    Case("gqa", heads=64, kv_heads=2),
    Case("tile_tail", topk=65),
    Case("multi_tile", topk=128, sk=139),
    Case("single_slot", topk=64, pattern="single"),
    Case("empty", pattern="empty"),
    Case("mixed_lengths", sq=6, pattern="mixed"),
    Case("invalid_holes", pattern="holes"),
    Case("all_invalid", pattern="invalid"),
    Case("duplicates", pattern="duplicates"),
    Case("collisions", pattern="collisions", sq=9),
    Case("no_lengths", lengths=False),
    Case("zero_scale", scale=0.0),
    Case("negative_scale", scale=-0.08),
    Case("explicit_scale", scale=0.17),
    Case("zero_dout", pattern="zero_dout"),
    Case("cli", cli=True),
    Case("cli_mixed_lengths", cli=True, pattern="mixed", sq=6),
    Case("cli_invalid_holes", cli=True, pattern="holes"),
]


def fake_to_real(dim, device):
    """Vector of real column indices indexed by fake column."""
    f = torch.arange(dim, device=device)
    return (f // 16) * 16 + ((f % 16) // 4) * 2 + ((f % 4) // 2) * 8 + f % 2


def encode_dkv(real, padded_sk):
    b, sk, h, d = real.shape
    padded = torch.zeros(b, h, padded_sk, d, device=real.device, dtype=torch.float32)
    padded[:, :, :sk] = real.permute(0, 2, 1, 3)[..., fake_to_real(d, real.device)]
    return padded.reshape(b, h, -1)


def decode_dkv(workspace, sk, dim):
    b, h, flat = workspace.shape
    fake = workspace.reshape(b, h, flat // dim, dim)[:, :, :sk]
    inverse = torch.argsort(fake_to_real(dim, workspace.device))
    return fake[..., inverse].permute(0, 2, 1, 3).contiguous()


def valid_indices(args, config, b, s):
    idx = args[7][b, s].long()
    length = int(args[8][b, s]) if config["have_topk_length"] else config["max_topk"]
    length = min(max(length, 0), config["max_topk"])
    slots = torch.arange(idx.numel(), device=idx.device)
    return idx, (slots < length) & (idx >= 0) & (idx < args[1].shape[1])


def reference_gradients(config, args):
    """Use supplied saved statistics, not a recomputed softmax/delta.

    This oracle intentionally uses FP32 math, without emulating the original's
    low-precision P/dS staging. CUDA comparisons therefore need tolerances.
    """
    q, kv, dout, lse, delta = args[:5]
    bsz, sq, hq, d = q.shape
    dv = dout.shape[-1]
    ratio = config["qhead_per_kvhead"]
    dq = torch.zeros_like(q, dtype=torch.float32)
    dkv = torch.zeros_like(kv, dtype=torch.float32)
    cli = torch.full_like(args[9], float("nan")) if args[9] is not None else None
    for b in range(bsz):
        for s in range(sq):
            idx, valid = valid_indices(args, config, b, s)
            ids = idx[valid]
            head_probs = []
            for g in range(kv.shape[2]):
                sl = slice(g * ratio, (g + 1) * ratio)
                keys = kv[b, ids, g].float()
                query = q[b, s, sl].float()
                upstream = dout[b, s, sl].float()
                logits = (query @ keys.T) * args[13]
                p = torch.exp2(logits * math.log2(math.e) - lse[b, s, sl, None])
                dp = upstream @ keys[:, :dv].T
                ds = p * (dp - delta[b, s, sl, None]) * args[13]
                dq[b, s, sl] = ds @ keys
                contribution = ds.T @ query
                contribution[:, :dv] += p.T @ upstream
                dkv[b, :, g].index_add_(0, ids, contribution)
                head_probs.append(p.sum(0))
            if cli is not None:
                # Only single-head-tile MQA is supported for CLI comparisons.
                length = (int(args[8][b, s]) if config["have_topk_length"]
                          else config["max_topk"])
                length = min(max(length, 0), config["max_topk"])
                cli[b, s, :length] = 0
                cli[b, s, valid] = sum(head_probs) / args[10]
    return dq, dkv, cli


class ReferenceLauncher:
    """Harness plumbing backend, never used implicitly for the CUDA candidate."""

    def __init__(self, **config):
        self.config = config

    def __call__(self, *args):
        dq, dkv, cli = reference_gradients(self.config, args)
        args[5].copy_(dq)
        args[6].add_(encode_dkv(dkv, args[12]))
        if cli is not None:
            touched = ~torch.isnan(cli)
            args[9][touched] = cli[touched]


def make_fixture(case, dtype=torch.bfloat16, device="cpu"):
    gen = torch.Generator(device=device).manual_seed(case.seed)
    def rand(*shape):
        return torch.randn(*shape, generator=gen, device=device, dtype=torch.float32).to(dtype)
    q = rand(case.batch, case.sq, case.heads * case.kv_heads, case.dim)
    kv = rand(case.batch, case.sk, case.kv_heads, case.dim)
    dout = rand(case.batch, case.sq, case.heads * case.kv_heads, case.dv)
    idx = torch.randint(case.sk, (case.batch, case.sq, case.topk),
                        generator=gen, device=device, dtype=torch.int32)
    lengths = torch.full((case.batch, case.sq), case.topk, device=device, dtype=torch.int32)
    if case.pattern == "single":
        lengths.fill_(1)
    elif case.pattern == "empty":
        lengths.zero_()
    elif case.pattern == "mixed":
        values = [-5, 0, 1, 63, 64, case.topk + 11]
        lengths[:] = torch.tensor(values[:case.sq], device=device)
    elif case.pattern == "holes":
        idx[..., ::3] = -1
        idx[..., 1::3] = case.sk + 7
    elif case.pattern == "invalid":
        idx.fill_(-1)
    elif case.pattern == "duplicates":
        idx.fill_(case.sk - 1)
    elif case.pattern == "collisions":
        idx[:] = torch.arange(case.topk, device=device) % min(7, case.sk)
    elif case.pattern == "zero_dout":
        dout.zero_()
    if not case.lengths:
        lengths.fill_(-99)  # Verify that this tensor really is ignored.
    padded_sq = math.ceil(case.sq / 64) * 64
    padded_sk = math.ceil(case.sk / 64) * 64
    lse = torch.zeros(case.batch, padded_sq, q.shape[2], device=device)
    delta = torch.zeros_like(lse)
    dq = torch.full_like(q, float("nan"))
    accum = torch.zeros(case.batch, case.kv_heads, padded_sk * case.dim, device=device)
    cli = torch.full_like(idx, float("nan"), dtype=torch.float32) if case.cli else None
    stream = None
    if torch.device(device).type == "cuda":
        import cuda.bindings.driver as cuda
        stream = cuda.CUstream(torch.cuda.current_stream(device).cuda_stream)
    args = [q, kv, dout, lse, delta, dq, accum, idx, lengths, cli,
            q.shape[2], 1, padded_sk,
            case.scale if case.scale is not None else case.dim ** -0.5, stream]
    # dtype is CUTLASS Numeric for CUDA, not torch.dtype. CPU tests do not
    # require importing CUTLASS.
    numeric = dtype
    if torch.device(device).type == "cuda":
        import cutlass
        numeric = cutlass.BFloat16 if dtype == torch.bfloat16 else cutlass.Float16
    config = dict(dtype=numeric, head_dim=case.dim, head_dim_v=case.dv,
                  qhead_per_kvhead=case.heads, tile_m=64, tile_n=64,
                  num_threads=256, have_topk_length=case.lengths,
                  max_topk=case.topk, emit_cli_target=case.cli)
    # Forward statistics from the same quantized inputs, with rounded output
    # before the FP32 delta reduction, like the original preprocess.
    for b in range(case.batch):
        for s in range(case.sq):
            ids, valid = valid_indices(args, config, b, s)
            ids = ids[valid]
            for g in range(case.kv_heads):
                sl = slice(g * case.heads, (g + 1) * case.heads)
                if ids.numel() == 0:
                    continue  # Safe finite LSE/delta for fully masked rows.
                keys = kv[b, ids, g].float()
                logits = q[b, s, sl].float() @ keys.T * args[13]
                natural_lse = torch.logsumexp(logits, -1)
                p = torch.softmax(logits, -1)
                out = (p @ keys[:, :case.dv]).to(dtype)
                lse[b, s, sl] = natural_lse * math.log2(math.e)
                delta[b, s, sl] = (out.float() * dout[b, s, sl].float()).sum(-1)
    return config, tuple(args)


def clone_args(args):
    return tuple(x.clone() if isinstance(x, torch.Tensor) else x for x in args)


class OriginalLauncher:
    """Compile the LOCAL 15-argument class, not the installed 11-argument one."""

    def __init__(self, **config):
        from .dsa_bwd_sm90 import FlashAttentionDSABackwardSm90
        self.kernel = FlashAttentionDSABackwardSm90(**config)
        self.compiled = None

    def __call__(self, *args):
        import cutlass
        import cutlass.cute as cute
        from cudnn.deepseek_sparse_attention.utils.tensor_conversion import to_cute_tensor
        if self.compiled is None:
            descriptors = [to_cute_tensor(t) if isinstance(t, torch.Tensor) else t
                           for t in args]
            for i in (10, 11, 12):
                descriptors[i] = cutlass.Int32(descriptors[i])
            descriptors[13] = cutlass.Float32(descriptors[13])
            self.compiled = cute.compile(self.kernel, *descriptors,
                                         options="--enable-tvm-ffi")
        self.compiled(*args)


def launcher(backend, config):
    if backend == "reference":
        return ReferenceLauncher(**config)
    if backend == "original":
        return OriginalLauncher(**config)
    if backend == "cuda":
        module = importlib.import_module(".my_cuda_dsa_bwd_sm90", __package__)
        return module.FlashAttentionDSABackwardSm90(**config)
    raise ValueError(f"Unknown backend: {backend}")


def assert_grad_close(actual, expected, dtype, label, exact=False):
    """Elementwise check with diagnostic max and relative L2 errors."""
    actual, expected = actual.float(), expected.float()
    diff = actual - expected
    max_error = diff.abs().max().item()
    relative_l2 = (diff.norm() / expected.norm().clamp_min(1e-12)).item()
    # The original rounds P/dS before GEMMs; cancellation near zero also needs
    # an absolute allowance. These are starting tolerances, not bitwise parity.
    rtol, atol = ((1e-5, 1e-5) if exact else
                  ((0.06, 0.06) if dtype == torch.bfloat16 else (0.015, 0.015)))
    try:
        torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
    except AssertionError as exc:
        raise AssertionError(
            f"{label}: max_abs={max_error:.6g}, relative_l2={relative_l2:.6g}\n{exc}"
        ) from exc
