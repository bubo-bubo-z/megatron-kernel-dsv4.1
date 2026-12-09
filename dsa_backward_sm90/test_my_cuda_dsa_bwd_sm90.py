"""Run with python -m pytest from the repository root; see CUDA_BWD_TESTING.md."""

import ast
import inspect
import math
import os
from pathlib import Path

import pytest
import torch

from .cuda_bwd_harness import (
    CASES, Case, assert_grad_close, clone_args, decode_dkv, encode_dkv,
    fake_to_real, launcher, make_fixture, reference_gradients,
)
from .my_cuda_dsa_bwd_sm90 import FlashAttentionDSABackwardSm90


BACKEND = os.environ.get("DSA_BWD_BACKEND", "cuda")


def device(force_cuda=False):
    if BACKEND == "reference" and not force_cuda:
        return "cpu"
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required; use DSA_BWD_BACKEND=reference to test harness plumbing")
    if torch.cuda.get_device_capability()[0] != 9:
        pytest.skip("This suite targets SM90")
    return "cuda"


def sync(args):
    if args[0].is_cuda:
        torch.cuda.synchronize(args[0].device)


def assert_inputs_unchanged(before, after):
    for i in (0, 1, 2, 3, 4, 7, 8):
        torch.testing.assert_close(after[i], before[i], rtol=0, atol=0)


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.name)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_backward(case, dtype):
    config, args = make_fixture(case, dtype, device())
    before = clone_args(args)
    expected_q, expected_kv, expected_cli = reference_gradients(config, before)
    result = launcher(BACKEND, config)(*args)
    sync(args)
    assert result is None, "Match the original in-place ABI; do not return allocated gradients"
    assert_inputs_unchanged(before, args)
    assert_grad_close(args[5], expected_q.to(dtype), dtype, "dQ", BACKEND == "reference")
    expected_workspace = encode_dkv(expected_kv, args[12])
    assert_grad_close(args[6], expected_workspace, dtype, "raw dKV workspace",
                      BACKEND == "reference")
    assert_grad_close(decode_dkv(args[6], case.sk, case.dim), expected_kv,
                      dtype, "decoded dKV", BACKEND == "reference")
    if expected_cli is not None:
        touched = ~torch.isnan(expected_cli)
        assert_grad_close(args[9][touched], expected_cli[touched], dtype,
                          "CLI", BACKEND == "reference")
        assert torch.isnan(args[9][~touched]).all(), "Untouched CLI slots were modified"
    # All logical KV contributions stop at Sk; padded rows must stay zero.
    rows = args[6].reshape(case.batch, case.kv_heads, args[12], case.dim)
    assert torch.count_nonzero(rows[:, :, case.sk:]) == 0
    if case.pattern in ("empty", "invalid", "zero_dout"):
        assert torch.count_nonzero(args[5]) == 0
        assert torch.count_nonzero(args[6]) == 0


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_existing_workspace_and_repeated_launch(dtype):
    config, args = make_fixture(Case("accumulate", pattern="collisions"), dtype, device())
    # A nonzero initial workspace catches an implementation that silently clears it.
    args[6].fill_(0.125)
    initial = args[6].clone()
    expected_q, expected_kv, _ = reference_gradients(config, args)
    addition = encode_dkv(expected_kv, args[12])
    kernel = launcher(BACKEND, config)
    for count in (1, 2):
        args[5].fill_(float("nan"))
        assert kernel(*args) is None
        sync(args)
        assert_grad_close(args[5], expected_q.to(dtype), dtype, "overwritten dQ",
                          BACKEND == "reference")
        assert_grad_close(args[6], initial + count * addition, dtype, "additive dKV",
                          BACKEND == "reference")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_supplied_saved_statistics(dtype):
    config, args = make_fixture(Case("saved_stats"), dtype, device())
    # A candidate must not silently recompute LSE or delta from q/kv/dO.
    args[3].add_(0.75)
    args[4].add_(0.3)
    dq, dkv, _ = reference_gradients(config, args)
    launcher(BACKEND, config)(*args)
    sync(args)
    assert_grad_close(args[5], dq.to(dtype), dtype, "saved-stat dQ", BACKEND == "reference")
    assert_grad_close(args[6], encode_dkv(dkv, args[12]), dtype, "saved-stat dKV",
                      BACKEND == "reference")


def test_nondefault_stream():
    if BACKEND == "reference":
        pytest.skip("CUDA stream test")
    dev = device()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        config, args = make_fixture(Case("stream", dim=576), torch.float16, dev)
        dq, dkv, _ = reference_gradients(config, args)
        launcher(BACKEND, config)(*args)
        # Clone on the supplied stream before waiting. A wrong-stream launch
        # can race these reads even if a later device-wide sync would hide it.
        observed_q, observed_kv = args[5].clone(), args[6].clone()
    stream.synchronize()
    assert_grad_close(observed_q, dq.to(torch.float16), torch.float16, "stream dQ")
    assert_grad_close(observed_kv, encode_dkv(dkv, args[12]), torch.float16, "stream dKV")


@pytest.mark.parametrize("dim", [16, 512, 576])
def test_workspace_permutation(dim):
    real = torch.arange(2 * 7 * 2 * dim, dtype=torch.float32).reshape(2, 7, 2, dim)
    encoded = encode_dkv(real, 64)
    torch.testing.assert_close(decode_dkv(encoded, 7, dim), real, rtol=0, atol=0)
    # Independently pin the first group; roundtrip alone can miss two wrong maps.
    assert fake_to_real(16, "cpu").tolist() == [
        0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15
    ]


def test_interface_matches_original_source():
    # Parse without importing the original's currently missing dependencies.
    source = Path(__file__).with_name("dsa_bwd_sm90.py").read_text()
    tree = ast.parse(source)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "FlashAttentionDSABackwardSm90")
    for method in ("__init__", "__call__"):
        node = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == method)
        names = [arg.arg for arg in node.args.args]
        signature = inspect.signature(getattr(FlashAttentionDSABackwardSm90, method))
        assert list(signature.parameters) == names
        if method == "__init__":
            defaults = [ast.literal_eval(n) for n in node.args.defaults]
            assert [signature.parameters[n].default for n in names[-len(defaults):]] == defaults


def test_python_forwards_to_native_host(monkeypatch):
    from types import SimpleNamespace
    from . import my_cuda_dsa_bwd_sm90 as wrapper

    calls = []
    extension = SimpleNamespace(dsa_backward=lambda *values: calls.append(values))
    monkeypatch.setattr(wrapper, "_load_cuda_extension", lambda: extension)
    q = SimpleNamespace(is_cuda=True, device="cuda:0")
    runtime = [q] + [object() for _ in range(9)] + [64, 1, 128, 0.1, 12345]
    kernel = wrapper.FlashAttentionDSABackwardSm90(
        dtype="sentinel_dtype", head_dim=576, head_dim_v=512, num_threads=256,
        max_topk=64,
    )
    assert kernel(*runtime) is None
    assert calls[0][:15] == tuple(runtime)
    config = calls[0][15]
    assert "dtype" not in config
    assert config["head_dim"] == 576 and config["head_dim_v"] == 512
    assert config["num_threads"] == 256 and config["max_topk"] == 64
    # Explicit zero must NOT be replaced by the current stream.
    runtime[-1] = 0
    kernel(*runtime)
    assert calls[-1][14] == 0
    monkeypatch.setattr(torch.cuda, "current_stream",
                        lambda dev: SimpleNamespace(cuda_stream=98765))
    runtime[-1] = None
    kernel(*runtime)
    assert calls[-1][14] == 98765


@pytest.mark.parametrize("pattern", ["random", "duplicates", "holes", "empty"])
def test_oracle_against_autograd(pattern):
    # Double-precision forward + autograd validates equations independently of
    # the saved-stat oracle and verifies shared K/V and duplicate scatter.
    case = Case("autograd", heads=4, kv_heads=2, dim=16, dv=8, topk=5,
                sq=2, sk=7, pattern=pattern)
    config, original = make_fixture(case, torch.float32)
    args = list(original)
    q = args[0].double().requires_grad_()
    kv = args[1].double().requires_grad_()
    upstream = args[2].double()
    loss = (q.sum() + kv.sum()) * 0
    for b in range(case.batch):
        for s in range(case.sq):
            from .cuda_bwd_harness import valid_indices
            idx, valid = valid_indices(args, config, b, s)
            ids = idx[valid]
            if ids.numel() == 0:
                continue
            for g in range(case.kv_heads):
                sl = slice(g * case.heads, (g + 1) * case.heads)
                keys = kv[b, ids, g]
                logits = q[b, s, sl] @ keys.T * args[13]
                out = logits.softmax(-1) @ keys[:, :case.dv]
                loss = loss + (out * upstream[b, s, sl]).sum()
                args[3][b, s, sl] = logits.logsumexp(-1).detach().float() * math.log2(math.e)
                args[4][b, s, sl] = (out * upstream[b, s, sl]).sum(-1).detach().float()
    loss.backward()
    dq, dkv, _ = reference_gradients(config, args)
    torch.testing.assert_close(dq.double(), q.grad, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(dkv.double(), kv.grad, rtol=2e-5, atol=2e-6)


@pytest.mark.skipif(os.environ.get("DSA_BWD_COMPARE_ORIGINAL") != "1",
                    reason="Opt-in local CuTe parity test; requires original dependencies")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("dim", [512, 576])
def test_candidate_against_local_original(dtype, dim):
    config, args = make_fixture(Case("parity", dim=dim), dtype, device(force_cuda=True))
    candidate, original = clone_args(args), clone_args(args)
    # Explicit cuda backend even if the plumbing backend was selected.
    launcher("original", config)(*original)
    launcher("cuda", config)(*candidate)
    sync(args)
    assert_grad_close(candidate[5], original[5], dtype, "CUDA versus local original dQ")
    assert_grad_close(candidate[6], original[6], dtype, "CUDA versus local original dKV")
