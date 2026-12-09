// Native CUDA C++ implementation entry point for the Python correctness harness.
// Both the pybind binding and host launcher live here; no separate .cpp needed.
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <optional>

namespace py = pybind11;

// Device-compatible ordinary-path launch parameters. Tensor storage remains
// owned by Python. All tensors validated below are contiguous; use int64_t
// offsets when addressing them to avoid overflow for large sequences.
struct DsaBackwardParams {
    const void* q;
    const void* kv;
    const void* dout;
    const float* lse_log2;
    const float* delta;
    void* dq;
    float* dkv_accum;
    const int32_t* topk_indices;
    const int32_t* topk_lengths;
    float* cli_target;
    int64_t batch, sq, sk, hq, hkv, dim, dv, topk_capacity;
    int64_t padded_sq, padded_sk;
    int64_t qhead_per_kvhead, tile_m, tile_n, num_threads, max_topk;
    int32_t cli_target_head_count, num_waves;
    float softmax_scale;
    bool have_topk_length, emit_cli_target, is_bf16;
};

// Convert a REAL gradient column to its storage offset in the original
// fake-column accumulator. Row stride is dim for the tested D=512/576.
__device__ __forceinline__ int64_t real_to_fake_col(int64_t real) {
    const int64_t within = real % 16;
    return (real / 16) * 16 + ((within % 8) / 2) * 4
           + (within / 8) * 2 + within % 2;
}

template<typename scalar_t>
__global__ void __launch_bounds__(256) dsa_backward_kernel(DsaBackwardParams params) {
    extern __shared__ float smem[];
    int64_t query = blockIdx.x;
    int64_t batch = blockIdx.z;
    int64_t q_head = blockIdx.y;
    int64_t q_seq_len = params.sq;
    int64_t q_head_num = params.hq;
    int64_t dimq = params.dim;
    int64_t kv_head = q_head / params.qhead_per_kvhead;
    int64_t kv_seq_len = params.sk;
    int64_t kv_head_num = params.hkv;
    int64_t dimv = params.dv;
    int64_t dout_row = batch * q_seq_len * q_head_num * dimv + query * q_head_num * dimv + q_head * dimv;
    int64_t q_row = batch * q_seq_len * q_head_num * dimq + query * q_head_num * dimq + q_head * dimq;
    const scalar_t *kv = static_cast<const scalar_t *>(params.kv);
    const scalar_t *dout = static_cast<const scalar_t *>(params.dout);
    const scalar_t *q = static_cast<const scalar_t *>(params.q);
    scalar_t *dq = static_cast<scalar_t *>(params.dq);
    
    int64_t topk_row = batch * q_seq_len + query;
    int64_t topk_indices_offset = topk_row * params.topk_capacity;
    const int32_t *topk_indices = params.topk_indices + topk_indices_offset;
    int64_t topk_length = min(params.max_topk, params.have_topk_length ? params.topk_lengths[topk_row] : params.max_topk);
    /* dP */
    float *dP = smem;
    for (int i = threadIdx.x; i < params.max_topk; i += blockDim.x)
        dP[i] = 0.0f;
    __syncthreads();
    for (int i = 0; i < topk_length; ++i) {
        int kv_row = topk_indices[i];
        if (kv_row < 0 || kv_row >= kv_seq_len) {
            continue;
        }
        float dP_accum = 0.0f;
        for (int j = threadIdx.x; j < dimv; j += blockDim.x) {
            int64_t kv_index = batch * kv_seq_len * kv_head_num * dimq + kv_row * kv_head_num * dimq + kv_head * dimq + j;
            int64_t dout_idx = dout_row + j;
            dP_accum += static_cast<float>(kv[kv_index])
                        * static_cast<float>(dout[dout_idx]);
        }
        atomicAdd(&dP[i], dP_accum);
    }
    __syncthreads();
    /* logits */
    float *logits = smem + params.max_topk;
    for (int i = threadIdx.x; i < params.max_topk; i += blockDim.x)
        logits[i] = 0.0f;
    __syncthreads();
    for (int i = 0; i < topk_length; i++) {
        int kv_row = topk_indices[i];
        if (kv_row < 0 || kv_row >= kv_seq_len) {
            continue;
        }
        float logits_accum = 0.0f;
        for (int j = threadIdx.x; j < dimq; j += blockDim.x) {
            int64_t q_index = q_row + j;
            int64_t kv_index = batch * kv_seq_len * kv_head_num * dimq + kv_row * kv_head_num * dimq + kv_head * dimq + j;
            logits_accum += static_cast<float>(q[q_index])
                      * static_cast<float>(kv[kv_index]);
        }
        atomicAdd(&logits[i], logits_accum * params.softmax_scale);
    }
    __syncthreads();
    /* P dS */
    float *dS = dP;
    float *P = logits;
    constexpr float kLog2e = 1.4426950408889634f;
    // invalid slots are zero-init in logits already, so P would simply inheret
    for (int i = threadIdx.x; i < topk_length; i += blockDim.x) {
        int64_t kv_row = topk_indices[i];
        if (kv_row < 0 || kv_row >= kv_seq_len)
            continue;
        int64_t lse_log2_index = batch * params.padded_sq * q_head_num + query * q_head_num + q_head;
        P[i] = exp2f(logits[i]*kLog2e - params.lse_log2[lse_log2_index]);
        dS[i] = P[i] * (dP[i] - params.delta[lse_log2_index]) * params.softmax_scale;
    }
    __syncthreads();
    /* dq */
    for (int i = threadIdx.x; i < dimq; i += blockDim.x) {
        float dq_accum = 0.0f;
        for (int j = 0; j < topk_length; ++j) {
            int64_t kv_row = topk_indices[j];
            int64_t kv_index = batch * kv_seq_len * kv_head_num * dimq + kv_row * kv_head_num * dimq + kv_head * dimq + i;
            if (kv_row < 0 || kv_row >= kv_seq_len)
                continue;
            dq_accum += dS[j] * kv[kv_index];
        }
        dq[q_row + i] = static_cast<float>(dq_accum);
    }
    __syncthreads();
    /* dkv */
    for (int i = 0; i < topk_length; i++) {
        int64_t kv_row = topk_indices[i];
        if (kv_row < 0 || kv_row >= kv_seq_len)
            continue;
        for (int j = threadIdx.x; j < dimq; j += blockDim.x) {
            int64_t q_idx = q_row + j;
            int64_t dout_idx = dout_row + j;
            int64_t dkv_idx = batch * kv_head_num * params.padded_sk * dimq + kv_head * params.padded_sk * dimq + kv_row * dimq + real_to_fake_col(j);
            float dk_accum = dS[i] * q[q_idx];
            float dv_accum = 0.0f;
            if (j < dimv) {
                dv_accum = P[i] * dout[dout_idx];
            }
            atomicAdd(&params.dkv_accum[dkv_idx], dk_accum + dv_accum);
        }
    }
    __syncthreads();
}

void launch_dsa_backward_cuda(const DsaBackwardParams& params, cudaStream_t stream) {
    // TODO: replace this error with your host dispatch and kernel launch:
    //   dim3 grid(...);
    //   dim3 block(params.num_threads);
    //   dsa_backward_kernel<<<grid, block, smem_bytes, stream>>>(params);
    //   C10_CUDA_KERNEL_LAUNCH_CHECK();
    //
    // Dispatch BF16/FP16 with params.is_bf16. Use THIS stream, not stream 0.
    // Keep the error until a real implementation writes all required outputs.
    dim3 grid(params.sq, params.hq, params.batch);
    size_t smem = params.max_topk * sizeof(float);/* store dP */
    smem += params.max_topk * sizeof(float);/* store logits */

    if (params.is_bf16) {
        dsa_backward_kernel<at::BFloat16><<<grid, 256, smem, stream>>>(params);
    } else {
        dsa_backward_kernel<at::Half><<<grid, 256, smem, stream>>>(params);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Bound host function: runtime arguments retain the Python ABI order.
// config contains all constructor options except dtype (inferred from Q).
void dsa_backward(
    const at::Tensor& mQ, const at::Tensor& mKV, const at::Tensor& mdO,
    const at::Tensor& mLSE, const at::Tensor& mdPsum,
    const at::Tensor& mdQ, const at::Tensor& mdKV,
    const at::Tensor& mTopkIdxs, const at::Tensor& mTopkLength,
    const std::optional<at::Tensor>& mCliTarget,
    int32_t cli_target_head_count, int32_t num_waves,
    int32_t padded_seqlen_kv, float softmax_scale,
    uint64_t stream_handle, const py::dict& config) {
    TORCH_CHECK(mQ.is_cuda(), "mQ must be CUDA");
    const c10::cuda::CUDAGuard device_guard(mQ.device());
    auto check = [&](const at::Tensor& t, at::ScalarType dtype, const char* name) {
        TORCH_CHECK(t.is_cuda() && t.device() == mQ.device(),
                    name, " must be on the same CUDA device as mQ");
        TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
        TORCH_CHECK(t.scalar_type() == dtype, name, " has an unexpected dtype");
    };
    TORCH_CHECK(mQ.scalar_type() == at::kHalf || mQ.scalar_type() == at::kBFloat16,
                "mQ must be FP16 or BF16");
    const auto dtype = mQ.scalar_type();
    check(mQ, dtype, "mQ"); check(mKV, dtype, "mKV"); check(mdO, dtype, "mdO");
    check(mdQ, dtype, "mdQ"); check(mLSE, at::kFloat, "mLSE");
    check(mdPsum, at::kFloat, "mdPsum"); check(mdKV, at::kFloat, "mdKV");
    check(mTopkIdxs, at::kInt, "mTopkIdxs");
    check(mTopkLength, at::kInt, "mTopkLength");
    TORCH_CHECK(mQ.dim() == 4 && mKV.dim() == 4 && mdO.dim() == 4,
                "Q, KV, dO must be rank-4");
    TORCH_CHECK(mLSE.dim() == 3 && mdPsum.sizes() == mLSE.sizes(),
                "LSE and delta must have matching rank-3 shapes");
    TORCH_CHECK(mdQ.sizes() == mQ.sizes(), "dQ must match Q shape");
    TORCH_CHECK(mTopkIdxs.dim() == 3 && mTopkLength.dim() == 2 && mdKV.dim() == 3,
                "Expected rank-3 indices/workspace and rank-2 lengths");

    auto integer = [&](const char* key) { return config[key].cast<int64_t>(); };
    auto boolean = [&](const char* key) { return config[key].cast<bool>(); };
    TORCH_CHECK(!boolean("deterministic") && !boolean("conflict_rank"),
                "This skeleton supports only ordinary accumulation; "
                "implement relay scratch layouts before enabling deterministic modes");
    const int64_t b = mQ.size(0), sq = mQ.size(1), hq = mQ.size(2), d = mQ.size(3);
    const int64_t sk = mKV.size(1), hkv = mKV.size(2), dv = mdO.size(3);
    const int64_t ratio = integer("qhead_per_kvhead");
    TORCH_CHECK(b > 0 && sq > 0 && sk > 0 && hkv > 0 && ratio > 1,
                "Nonempty MQA/GQA inputs required");
    TORCH_CHECK(mKV.size(0) == b && mKV.size(3) == d && hq == hkv * ratio,
                "KV shape or head ratio does not match Q");
    TORCH_CHECK(d == integer("head_dim") && dv == integer("head_dim_v")
                && (d == 512 || d == 576) && dv == 512,
                "Skeleton currently expects D/Dv=512/512 or 576/512");
    TORCH_CHECK(mdO.size(0) == b && mdO.size(1) == sq && mdO.size(2) == hq,
                "dO shape does not match Q");
    TORCH_CHECK(mLSE.size(0) == b && mLSE.size(1) >= sq && mLSE.size(2) == hq,
                "LSE/delta shape does not match Q");
    TORCH_CHECK(mTopkIdxs.size(0) == b && mTopkIdxs.size(1) == sq
                && integer("max_topk") >= 0
                && integer("max_topk") <= mTopkIdxs.size(2),
                "Invalid index shape or max_topk");
    TORCH_CHECK(mTopkLength.size(0) == b && mTopkLength.size(1) == sq,
                "Lengths must have shape (B,Sq)");
    TORCH_CHECK(padded_seqlen_kv >= sk && mdKV.size(0) == b && mdKV.size(1) == hkv
                && mdKV.size(2) == int64_t(padded_seqlen_kv) * d,
                "dKV workspace must have shape (B,Hkv,padded_Sk*D)");
    if (mCliTarget) {
        check(*mCliTarget, at::kFloat, "mCliTarget");
        TORCH_CHECK(mCliTarget->sizes() == mTopkIdxs.sizes(),
                    "CLI shape must match top-k indices");
    }
    if (boolean("emit_cli_target")) {
        TORCH_CHECK(mCliTarget && cli_target_head_count > 0,
                    "CLI output and positive normalization divisor required");
        TORCH_CHECK(hkv == 1 && ratio == integer("tile_m"),
                    "CLI skeleton only supports single-head-tile MQA");
    }

    DsaBackwardParams p{};
    p.q = mQ.data_ptr(); p.kv = mKV.data_ptr(); p.dout = mdO.data_ptr();
    p.lse_log2 = mLSE.data_ptr<float>(); p.delta = mdPsum.data_ptr<float>();
    p.dq = mdQ.data_ptr(); p.dkv_accum = mdKV.data_ptr<float>();
    p.topk_indices = mTopkIdxs.data_ptr<int32_t>();
    p.topk_lengths = mTopkLength.data_ptr<int32_t>();
    p.cli_target = mCliTarget ? mCliTarget->data_ptr<float>() : nullptr;
    p.batch = b; p.sq = sq; p.sk = sk; p.hq = hq; p.hkv = hkv; p.dim = d; p.dv = dv;
    p.topk_capacity = mTopkIdxs.size(2); p.padded_sq = mLSE.size(1);
    p.padded_sk = padded_seqlen_kv; p.qhead_per_kvhead = ratio;
    p.tile_m = integer("tile_m"); p.tile_n = integer("tile_n");
    p.num_threads = integer("num_threads"); p.max_topk = integer("max_topk");
    p.cli_target_head_count = cli_target_head_count; p.num_waves = num_waves;
    p.softmax_scale = softmax_scale; p.have_topk_length = boolean("have_topk_length");
    p.emit_cli_target = boolean("emit_cli_target"); p.is_bf16 = dtype == at::kBFloat16;
    // All remaining options are available in config for future specialization.
    // A caller supplying an external stream owns its lifetime and must keep
    // tensor storage alive until its work completes.
    auto stream = reinterpret_cast<cudaStream_t>(static_cast<uintptr_t>(stream_handle));
    launch_dsa_backward_cuda(p, stream);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dsa_backward", &dsa_backward,
          "Native CUDA DSA backward host launcher (in-place)");
}
