"""Fill-in CUDA implementation with the local CuTe backward kernel's ABI.

The constructor specializes a kernel; __call__ launches it on ``stream``.
Runtime tensors are PyTorch tensors (the original uses CuTe descriptors at
compile time and PyTorch tensors through its compiled TVM-FFI launcher).
No reference fallback is provided: an unimplemented kernel must not pass tests.
"""

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def _load_cuda_extension():
    """JIT-build the .cu binding once per Python process, outside this repo."""
    from torch.utils.cpp_extension import load

    return load(
        name="my_cuda_dsa_bwd_sm90_ext",
        sources=[str(Path(__file__).with_suffix(".cu"))],
        extra_cuda_cflags=["-O3", "-lineinfo"],
        with_cuda=True,
        verbose=False,
    )


class FlashAttentionDSABackwardSm90:
    arch = 90

    def __init__(
        self,
        dtype,
        head_dim,
        head_dim_v=None,
        qhead_per_kvhead=64,
        tile_m=64,
        tile_n=64,
        KV_stage=1,
        PdS_stage=1,
        SdP_swapAB=False,
        dKV_swapAB=False,
        dQ_swapAB=False,
        num_threads=384,
        have_topk_length=True,
        max_topk=0,
        deterministic=False,
        conflict_rank=False,
        num_dkv_shards=1,
        relay_cluster_size=1,
        q_wave_ctas=1,
        padded_head_dim=0,
        emit_cli_target=False,
        physical_relay_cluster_size=None,
        conflict_rank_phases=2,
    ):
        # Preserve the exact constructor values for extension specialization.
        self.config = {k: v for k, v in locals().items() if k != "self"}
        self.head_dim_v = head_dim if head_dim_v is None else head_dim_v
        # Compilation is deferred to __call__, so CPU harness tests do not
        # require CUDA/nvcc. PyTorch manages the extension build cache.

    def __call__(
        self,
        mQ,
        mKV,
        mdO,
        mLSE,
        mdPsum,
        mdQ,
        mdKV,
        mTopkIdxs,
        mTopkLength,
        mCliTarget,
        cli_target_head_count,
        num_waves,
        padded_seqlen_kv,
        softmax_scale,
        stream,
    ):
        """Launch in place and return None, just like the original.

        Q: (B,Sq,Hkv*R,D); KV: (B,Sk,Hkv,D); dO: (B,Sq,Hkv*R,Dv).
        K and V share storage: V is KV[..., :Dv].
        LSE and delta: FP32 (B,padded_Sq,Hkv*R); LSE is log2, NOT ln.
        topk: INT32 (B,Sq,T), batch-local row indices, shared across heads.
        lengths: INT32 (B,Sq); ignored when have_topk_length=False.
        Clamp lengths to [0,max_topk]; mask indices outside [0,Sk).
        Duplicate indices are distinct softmax slots; scatter-add their gradients.

        Overwrite dQ (same shape/dtype as Q), including zero for empty rows.
        ADD to FP32 dKV (B,Hkv,padded_Sk*D) in fake-column layout:
          fake = nt*16 + rank*4 + k
          real = nt*16 + rank*2 + (k//2)*8 + k%2
        The harness currently exercises D=512 or 576, Dv=512, ordinary
        non-deterministic accumulation (no relay scratch/metadata).
        Optional CLI: (B,Sq,T), FP32; tests limit it to Hkv=1, R=tile_m.

        stream is cuda.bindings.driver.CUstream on CUDA. Launch on that exact
        stream, not the default stream; do not replace any supplied buffers.
        Only mdQ, mdKV, and optional mCliTarget may be mutated.
        """
        import torch

        if not mQ.is_cuda:
            raise ValueError("The native CUDA implementation requires CUDA tensors")
        # CUstream is an opaque integer handle. Preserve an explicitly supplied
        # zero handle (the default stream); None means the current PyTorch stream.
        stream_handle = (torch.cuda.current_stream(mQ.device).cuda_stream
                         if stream is None else int(stream))
        # Numeric dtype is represented by the tensor's scalar_type in C++.
        # Forward every other constructor option without silently dropping it.
        config = {k: v for k, v in self.config.items() if k != "dtype"}
        config["head_dim_v"] = self.head_dim_v
        _load_cuda_extension().dsa_backward(
            mQ, mKV, mdO, mLSE, mdPsum, mdQ, mdKV,
            mTopkIdxs, mTopkLength, mCliTarget,
            cli_target_head_count, num_waves, padded_seqlen_kv,
            softmax_scale, stream_handle, config,
        )
