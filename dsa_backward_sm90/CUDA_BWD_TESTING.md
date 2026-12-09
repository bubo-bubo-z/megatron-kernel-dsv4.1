# CUDA DSA backward implementation harness

Implement your CUDA kernels and `launch_dsa_backward_cuda` in
`my_cuda_dsa_bwd_sm90.cu`. The Python wrapper automatically JIT-compiles the
extension on its first CUDA call and invokes the bound `dsa_backward` host
function. The binding lives in the same `.cu` file, so no separate `.cpp` file
is needed. Its constructor names/defaults and 15 runtime
arguments match the **local** class in `dsa_bwd_sm90.py`. Tensor arguments at the
Python CUDA binding boundary are PyTorch tensors, not CuTe descriptors. No
allocation-return API is introduced: overwrite `mdQ`, add into `mdKV`, return
`None`. The CUDA host stub deliberately raises until you implement it.

The host binding validates contiguous tensors, installs the correct device
guard, builds `DsaBackwardParams`, and forwards the supplied stream handle.
Implement launches using that `cudaStream_t` and check launch errors with
`C10_CUDA_KERNEL_LAUNCH_CHECK()`. All constructor options except dtype are
forwarded as a configuration dictionary; dtype comes from Q's scalar type.
Only the ordinary 512/512 and 576/512 paths are scaffolded; other modes need
explicit implementation before relaxing the host checks.

Building requires a CUDA toolkit with `nvcc`, a C++ compiler, and Ninja.
PyTorch puts build artifacts in its extension cache, not the source directory.
For a Hopper-only build, set `TORCH_CUDA_ARCH_LIST=9.0`; optionally set
`MAX_JOBS=1` to limit build memory. After editing the `.cu` file, restart the
Python process to rebuild (the loaded module is cached within each process).

## Run from the repository root

```bash
# Your implementation: SM90, FP16 and BF16, all edge cases.
python -m pytest -q dsa_backward_sm90/test_my_cuda_dsa_bwd_sm90.py

# Quick iteration on one case/dtype.
python -m pytest -q dsa_backward_sm90/test_my_cuda_dsa_bwd_sm90.py -k 'baseline and bf16'

# Validate harness/oracle on CPU; this does NOT validate your implementation.
OMP_NUM_THREADS=1 DSA_BWD_BACKEND=reference python -m pytest -q dsa_backward_sm90/test_my_cuda_dsa_bwd_sm90.py

# Exercise the local original itself against the independent oracle.
DSA_BWD_BACKEND=original python -m pytest -q dsa_backward_sm90/test_my_cuda_dsa_bwd_sm90.py

# Direct candidate/original parity, once the original imports are repaired.
DSA_BWD_COMPARE_ORIGINAL=1 python -m pytest -q dsa_backward_sm90/test_my_cuda_dsa_bwd_sm90.py -k candidate_against_local_original
```

Do not interpret CPU reference passes or GPU skips as CUDA implementation
passes. Original import/compile errors intentionally fail, not skip or silently
fall back to the installed cuDNN kernel. At harness creation the local original
cannot import: `cudnn._cutlass_compat` and local `_sm90_relay` are missing.
The installed cuDNN launcher has an older 11-argument ABI and is not a substitute.

## Exact ordinary-path contract

Let `B,Sq,Sk,Hkv,R,D,Dv,T` denote batch, query/KV lengths, KV heads,
query heads per KV head, key/value dimensions and index capacity.

- `mQ`, `mKV`, `mdO`: contiguous FP16/BF16 `(B,Sq,Hkv*R,D)`,
  `(B,Sk,Hkv,D)`, `(B,Sq,Hkv*R,Dv)`.
- Unified K/V: values are `mKV[..., :Dv]`. Combine key and value gradients.
- `mLSE`, `mdPsum`: FP32 `(B,ceil(Sq/64)*64,Hkv*R)`.
  LSE is **base-2**, delta is `sum(rounded_forward_output.float()*dO.float())`.
  Use supplied statistics; don't recompute them in backward.
- `mdQ`: same shape/dtype as Q; overwrite even for empty rows.
- `mdKV`: FP32 `(B,Hkv,ceil(Sk/64)*64*D)` in fake-column layout, additive.
  For the tested D=512/576, dimension rounding adds no padding.
  `encode_dkv`/`decode_dkv` document and implement the column permutation.
- `mTopkIdxs`: INT32 `(B,Sq,T)`, batch-local indices shared by heads.
  `mTopkLength`: INT32 `(B,Sq)`; clamp to `[0,max_topk]`, or ignore it when
  `have_topk_length=False`. Invalid indices are masked, not rejected.
  Duplicates count as separate softmax slots and scatter to the same row.
  There is no additional causal/local mask.
- `mCliTarget`: optional FP32 `(B,Sq,T)` probability reduction output.
  CLI tests use only single-head-tile MQA; normalization divisor is Hq.
  Slots in the clamped valid-length prefix are written (zero for invalid
  indices within that prefix); other slots are left untouched.
- Scalars: `cli_target_head_count=Hq`, `num_waves=1`,
  `padded_seqlen_kv=ceil(Sk/64)*64`, explicit `softmax_scale`;
  `stream` is a `cuda.bindings.driver.CUstream`.
- The harness explicitly specializes `num_threads=256`, `tile_m=tile_n=64`,
  and `max_topk=T`. The original defaults 384 threads/zero top-k are not a
  usable launch configuration.

`make_fixture` returns `(constructor_kwargs, runtime_args)`, making it easy to
inspect tensor shapes/strides/dtypes or call your extension interactively.
Fixtures use deterministic seeds. Inputs are cloned for independent launches.

## Coverage and limits

The suite covers BF16/FP16, D/Dv=512/512 and 576/512, batches, 32/64/128
heads, GQA, partial/multiple top-k tiles, negative/oversized lengths, invalid
holes, fully masked rows, duplicate indices, scatter collisions, custom/zero/
negative scales, zero upstream gradients, saved-stat overrides, CLI, repeated
launches, nonzero workspace initialization, and a nondefault CUDA stream.
It checks raw workspace layout, decoded gradients, padding and input immutability.
Double-precision autograd independently validates the FP32 oracle equations.

The FP32 oracle does not emulate the original's low-precision probability/dS
staging or atomic reduction order. Starting elementwise tolerances are
BF16 `rtol=atol=0.06` and FP16 `rtol=atol=0.015`; failures print max absolute
and relative L2 errors. These are numerical checks, not bitwise equivalence.
Tighten/calibrate tolerances against the original when it becomes runnable.

Deterministic relay/conflict-rank scratch layouts and multi-head-tile CLI
reduction are **not** covered. The full constructor is preserved so these can
be added later; do not claim compatibility for those modes from this suite.
GQA uses a per-head workspace decoder because the original supplied
postprocess reads shard planes rather than selecting the output KV head.
