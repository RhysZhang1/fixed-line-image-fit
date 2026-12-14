import os

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")

import math
import time
import cupy as cp
import numpy as np
import torch

from renderer import hard_render_lines
from engine.registry import get_stopper, register_initializer
from engine.types import PipelineContext

_INIT_CUDA_SRC = r"""
#define PI_F 3.14159265358979323846f

__device__ __forceinline__ void eval_one_line_weighted(
    const float4* __restrict__ target4,
    const float4* __restrict__ canvas4,
    int H,
    int W,
    float rho,
    float th,
    float width,
    float alpha,
    int min_pixels,
    float* out_gain,
    float* out_cr,
    float* out_cg,
    float* out_cb
) {
    float cos_t = cosf(th);
    float sin_t = sinf(th);
    float hw = 0.5f * width;
    float half_w = 0.5f * (float)W;
    float half_h = 0.5f * (float)H;

    int m_cnt = 0;
    float m_w = 0.0f;
    float s_tr = 0.0f, s_tg = 0.0f, s_tb = 0.0f;
    float s_cr = 0.0f, s_cg = 0.0f, s_cb = 0.0f;
    float s_tc = 0.0f, s_cc = 0.0f;

    if (fabsf(cos_t) >= fabsf(sin_t)) {
        float inv_cos = 1.0f / cos_t;
        float dx = hw * fabsf(inv_cos);
        for (int iy = 0; iy < H; ++iy) {
            float y = ((float)iy + 0.5f) - half_h;
            float xc = (rho - y * sin_t) * inv_cos;
            int ix_min = (int)ceilf(xc - dx + half_w - 0.5f) - 1;
            int ix_max = (int)floorf(xc + dx + half_w - 0.5f) + 1;
            if (ix_min < 0) ix_min = 0;
            if (ix_max >= W) ix_max = W - 1;
            int row_off = iy * W;
            for (int ix = ix_min; ix <= ix_max; ++ix) {
                float x = ((float)ix + 0.5f) - half_w;
                float s = x * cos_t + y * sin_t - rho;
                if (fabsf(s) <= hw) {
                    int p = row_off + ix;
                    float4 tv = __ldg(&target4[p]);
                    float4 cv = __ldg(&canvas4[p]);
                    float w = tv.w;
                    m_cnt += 1;
                    m_w += w;
                    s_tr += w * tv.x; s_tg += w * tv.y; s_tb += w * tv.z;
                    s_cr += w * cv.x; s_cg += w * cv.y; s_cb += w * cv.z;
                    s_tc += w * (tv.x * cv.x + tv.y * cv.y + tv.z * cv.z);
                    s_cc += w * (cv.x * cv.x + cv.y * cv.y + cv.z * cv.z);
                }
            }
        }
    } else {
        float inv_sin = 1.0f / sin_t;
        float dy = hw * fabsf(inv_sin);
        for (int ix = 0; ix < W; ++ix) {
            float x = ((float)ix + 0.5f) - half_w;
            float yc = (rho - x * cos_t) * inv_sin;
            int iy_min = (int)ceilf(yc - dy + half_h - 0.5f) - 1;
            int iy_max = (int)floorf(yc + dy + half_h - 0.5f) + 1;
            if (iy_min < 0) iy_min = 0;
            if (iy_max >= H) iy_max = H - 1;
            for (int iy = iy_min; iy <= iy_max; ++iy) {
                float y = ((float)iy + 0.5f) - half_h;
                float s = x * cos_t + y * sin_t - rho;
                if (fabsf(s) <= hw) {
                    int p = iy * W + ix;
                    float4 tv = __ldg(&target4[p]);
                    float4 cv = __ldg(&canvas4[p]);
                    float w = tv.w;
                    m_cnt += 1;
                    m_w += w;
                    s_tr += w * tv.x; s_tg += w * tv.y; s_tb += w * tv.z;
                    s_cr += w * cv.x; s_cg += w * cv.y; s_cb += w * cv.z;
                    s_tc += w * (tv.x * cv.x + tv.y * cv.y + tv.z * cv.z);
                    s_cc += w * (cv.x * cv.x + cv.y * cv.y + cv.z * cv.z);
                }
            }
        }
    }

    if (m_cnt < min_pixels || m_w <= 1e-6f) {
        *out_gain = -1e30f;
        *out_cr = 0.0f; *out_cg = 0.0f; *out_cb = 0.0f;
        return;
    }

    float oma = 1.0f - alpha;
    float inv_am = 1.0f / (alpha * m_w);
    float dr = s_tr - oma * s_cr;
    float dg = s_tg - oma * s_cg;
    float db = s_tb - oma * s_cb;

    float cr_opt = fminf(1.0f, fmaxf(0.0f, dr * inv_am));
    float cg_opt = fminf(1.0f, fmaxf(0.0f, dg * inv_am));
    float cb_opt = fminf(1.0f, fmaxf(0.0f, db * inv_am));

    float a2w = alpha * alpha * m_w;
    float gain = 2.0f * alpha * (cr_opt * dr + cg_opt * dg + cb_opt * db)
               - a2w * (cr_opt * cr_opt + cg_opt * cg_opt + cb_opt * cb_opt)
               - 2.0f * alpha * s_tc
               + alpha * (2.0f - alpha) * s_cc;

    *out_gain = gain;
    *out_cr = cr_opt;
    *out_cg = cg_opt;
    *out_cb = cb_opt;
}

extern "C" __global__ void eval_weighted_radon_kernel(
    const float4* __restrict__ target4, // (H, W) with .w = pixel weight
    const float4* __restrict__ canvas4, // (H, W)
    float* __restrict__ out_gains,      // (K,)
    float* __restrict__ out_lines,      // (K, 5)
    float* __restrict__ block_max_val,  // (gridDim.x,)
    int* __restrict__ block_max_idx,    // (gridDim.x,)
    int H,
    int W,
    int n_theta,
    int n_rho,
    float width,
    float alpha,
    float theta_off,
    float u_off,
    int min_pixels
) {
    int tid = threadIdx.x;
    int idx = blockIdx.x * blockDim.x + tid;
    int K = n_theta * n_rho;

    float gain = -1e30f;
    if (idx < K) {
        int i_th = idx / n_rho;
        int i_r  = idx % n_rho;

        float th = ((float)i_th + theta_off) * (PI_F / (float)n_theta);
        float hw = 0.5f * width;
        float rho_bound = 0.5f * (float)W * fabsf(cosf(th)) + 0.5f * (float)H * fabsf(sinf(th)) + hw;
        float u = (((float)i_r + u_off) / (float)n_rho) * 2.0f - 1.0f;
        float rho = u * rho_bound;

        float cr, cg, cb;
        eval_one_line_weighted(
            target4, canvas4, H, W, rho, th, width, alpha, min_pixels,
            &gain, &cr, &cg, &cb
        );
        out_gains[idx] = gain;
        int lo = idx * 5;
        out_lines[lo + 0] = rho;
        out_lines[lo + 1] = th;
        out_lines[lo + 2] = cr;
        out_lines[lo + 3] = cg;
        out_lines[lo + 4] = cb;
    }

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[tid] = gain;
    s_idx[tid] = (idx < K) ? idx : -1;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_max_val[blockIdx.x] = s_val[0];
        block_max_idx[blockIdx.x] = s_idx[0];
    }
}

extern "C" __global__ void select_best_and_store_kernel(
    const float* __restrict__ block_max_val,
    const int* __restrict__ block_max_idx,
    const float* __restrict__ cand_lines,
    float* __restrict__ chosen_lines,
    int num_blocks,
    int step_idx
) {
    int tid = threadIdx.x;
    float best_v = -1e30f;
    int best_i = -1;
    for (int i = tid; i < num_blocks; i += 256) {
        float v = block_max_val[i];
        if (v > best_v) {
            best_v = v;
            best_i = block_max_idx[i];
        }
    }

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_val[tid + stride] > s_val[tid]) {
                s_val[tid] = s_val[tid + stride];
                s_idx[tid] = s_idx[tid + stride];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int win = s_idx[0];
        if (win < 0) win = 0;
        int src = win * 5;
        int dst = step_idx * 5;
        chosen_lines[dst + 0] = cand_lines[src + 0];
        chosen_lines[dst + 1] = cand_lines[src + 1];
        chosen_lines[dst + 2] = cand_lines[src + 2];
        chosen_lines[dst + 3] = cand_lines[src + 3];
        chosen_lines[dst + 4] = cand_lines[src + 4];
    }
}

extern "C" __global__ void apply_line_by_step_kernel(
    float4* __restrict__ canvas4,
    const float* __restrict__ chosen_lines,
    int step_idx,
    int H,
    int W,
    float width,
    float alpha
) {
    int ix = blockIdx.x * 16 + threadIdx.x;
    int iy = blockIdx.y * 16 + threadIdx.y;
    if (ix >= W || iy >= H) return;

    int off = step_idx * 5;
    float rho = chosen_lines[off + 0];
    float th  = chosen_lines[off + 1];
    float lr  = chosen_lines[off + 2];
    float lg  = chosen_lines[off + 3];
    float lb  = chosen_lines[off + 4];

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)iy + 0.5f) - 0.5f * (float)H;
    float s = __fadd_rn(__fmul_rn(x, cosf(th)), __fmul_rn(y, sinf(th))) - rho;
    if (fabsf(s) <= 0.5f * width) {
        int p = iy * W + ix;
        float4 cv = canvas4[p];
        float oma = 1.0f - alpha;
        cv.x = oma * cv.x + alpha * lr;
        cv.y = oma * cv.y + alpha * lg;
        cv.z = oma * cv.z + alpha * lb;
        canvas4[p] = cv;
    }
}

extern "C" __global__ void nms_pick_batch_kernel(
    float* __restrict__ gains,            // (K,) modified in-place
    const float* __restrict__ cand_lines, // (K, 5)
    float* __restrict__ picked_lines,     // (B, 5)
    int n_theta,
    int n_rho,
    int B,
    int r_th,
    int r_rho
) {
    int tid = threadIdx.x;
    int K = n_theta * n_rho;

    __shared__ float s_val[256];
    __shared__ int s_idx[256];
    __shared__ int s_win_idx;

    int n_box = (2 * r_th + 1) * (2 * r_rho + 1);
    int w_rho = 2 * r_rho + 1;

    for (int b = 0; b < B; ++b) {
        float best_v = -1e30f;
        int best_i = -1;
        for (int i = tid; i < K; i += 256) {
            float v = gains[i];
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }
        s_val[tid] = best_v;
        s_idx[tid] = best_i;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                if (s_val[tid + stride] > s_val[tid]) {
                    s_val[tid] = s_val[tid + stride];
                    s_idx[tid] = s_idx[tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            int win = s_idx[0];
            if (win < 0) win = 0;
            s_win_idx = win;
            int src = win * 5;
            int dst = b * 5;
            picked_lines[dst + 0] = cand_lines[src + 0];
            picked_lines[dst + 1] = cand_lines[src + 1];
            picked_lines[dst + 2] = cand_lines[src + 2];
            picked_lines[dst + 3] = cand_lines[src + 3];
            picked_lines[dst + 4] = cand_lines[src + 4];
        }
        __syncthreads();

        int win = s_win_idx;
        int ith0 = win / n_rho;
        int ir0  = win % n_rho;

        for (int cell = tid; cell < n_box; cell += 256) {
            int dth = (cell / w_rho) - r_th;
            int dr  = (cell % w_rho) - r_rho;
            int ith_raw = ith0 + dth;
            int ir = ir0 + dr;
            if (ith_raw < 0) {
                ith_raw += n_theta;
                ir = (n_rho - 1) - ir;
            } else if (ith_raw >= n_theta) {
                ith_raw -= n_theta;
                ir = (n_rho - 1) - ir;
            }
            if (ir >= 0 && ir < n_rho) {
                gains[ith_raw * n_rho + ir] = -1e30f;
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void refine_subpixel_kernel(
    const float4* __restrict__ target4,
    const float4* __restrict__ canvas4,
    float* __restrict__ picked_lines, // (B, 5) updated in-place
    int H,
    int W,
    int n_theta,
    int n_rho,
    float width,
    float alpha,
    int min_pixels
) {
    int b = blockIdx.x;
    int tid = threadIdx.x; // 128 threads, 0..120 evaluate 11x11 grid

    float rho_c = picked_lines[b * 5 + 0];
    float th_c  = picked_lines[b * 5 + 1];
    float hw = 0.5f * width;
    float rho_bound_c = 0.5f * (float)W * fabsf(cosf(th_c)) + 0.5f * (float)H * fabsf(sinf(th_c)) + hw;
    float u_c = (rho_bound_c > 1e-6f) ? (rho_c / rho_bound_c) : 0.0f;

    float d_th = (PI_F / (float)n_theta) * 0.2f;
    float d_u  = (2.0f / (float)n_rho) * 0.2f;

    float gain = -1e30f;
    float rho = rho_c, th = th_c, cr = 0.0f, cg = 0.0f, cb = 0.0f;

    if (tid < 121) {
        int it = (tid / 11) - 5;
        int ir = (tid % 11) - 5;
        th = th_c + (float)it * d_th;
        float u = fminf(0.999f, fmaxf(-0.999f, u_c + (float)ir * d_u));
        float rb = 0.5f * (float)W * fabsf(cosf(th)) + 0.5f * (float)H * fabsf(sinf(th)) + hw;
        rho = u * rb;
        eval_one_line_weighted(
            target4, canvas4, H, W, rho, th, width, alpha, min_pixels,
            &gain, &cr, &cg, &cb
        );
    }

    __shared__ float s_gain[128];
    __shared__ float s_param[128][5];
    s_gain[tid] = gain;
    s_param[tid][0] = rho;
    s_param[tid][1] = th;
    s_param[tid][2] = cr;
    s_param[tid][3] = cg;
    s_param[tid][4] = cb;
    __syncthreads();

    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_gain[tid + stride] > s_gain[tid]) {
                s_gain[tid] = s_gain[tid + stride];
                for (int m = 0; m < 5; ++m) {
                    s_param[tid][m] = s_param[tid + stride][m];
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0 && s_gain[0] > -1e29f) {
        for (int m = 0; m < 5; ++m) {
            picked_lines[b * 5 + m] = s_param[0][m];
        }
    }
}

extern "C" __global__ void recompute_and_apply_batch_kernel(
    const float4* __restrict__ target4,
    float4* __restrict__ canvas4,
    const float* __restrict__ picked_lines, // (B, 5)
    float* __restrict__ chosen_lines,       // (N, 5)
    int base_step,
    int B,
    int H,
    int W,
    float width,
    float alpha
) {
    int tid = threadIdx.x;
    float hw = 0.5f * width;
    float half_w = 0.5f * (float)W;
    float half_h = 0.5f * (float)H;
    float oma = 1.0f - alpha;

    __shared__ float s_red[7][256];
    __shared__ float s_rgb[3];

    for (int b = 0; b < B; ++b) {
        float rho = picked_lines[b * 5 + 0];
        float th  = picked_lines[b * 5 + 1];
        float cos_t = cosf(th);
        float sin_t = sinf(th);

        float m_w = 0.0f;
        float s_tr = 0.0f, s_tg = 0.0f, s_tb = 0.0f;
        float s_cr = 0.0f, s_cg = 0.0f, s_cb = 0.0f;

        bool row_major = fabsf(cos_t) >= fabsf(sin_t);
        if (row_major) {
            float inv_cos = 1.0f / cos_t;
            float dx = hw * fabsf(inv_cos);
            for (int iy = tid; iy < H; iy += 256) {
                float y = ((float)iy + 0.5f) - half_h;
                float xc = (rho - y * sin_t) * inv_cos;
                int ix_min = (int)ceilf(xc - dx + half_w - 0.5f) - 1;
                int ix_max = (int)floorf(xc + dx + half_w - 0.5f) + 1;
                if (ix_min < 0) ix_min = 0;
                if (ix_max >= W) ix_max = W - 1;
                int row_off = iy * W;
                for (int ix = ix_min; ix <= ix_max; ++ix) {
                    float x = ((float)ix + 0.5f) - half_w;
                    float s = __fadd_rn(__fmul_rn(x, cos_t), __fmul_rn(y, sin_t)) - rho;
                    if (fabsf(s) <= hw) {
                        int p = row_off + ix;
                        float4 tv = __ldg(&target4[p]);
                        float4 cv = canvas4[p];
                        float w = tv.w;
                        m_w += w;
                        s_tr += w * tv.x; s_tg += w * tv.y; s_tb += w * tv.z;
                        s_cr += w * cv.x; s_cg += w * cv.y; s_cb += w * cv.z;
                    }
                }
            }
        } else {
            float inv_sin = 1.0f / sin_t;
            float dy = hw * fabsf(inv_sin);
            for (int ix = tid; ix < W; ix += 256) {
                float x = ((float)ix + 0.5f) - half_w;
                float yc = (rho - x * cos_t) * inv_sin;
                int iy_min = (int)ceilf(yc - dy + half_h - 0.5f) - 1;
                int iy_max = (int)floorf(yc + dy + half_h - 0.5f) + 1;
                if (iy_min < 0) iy_min = 0;
                if (iy_max >= H) iy_max = H - 1;
                for (int iy = iy_min; iy <= iy_max; ++iy) {
                    float y = ((float)iy + 0.5f) - half_h;
                    float s = __fadd_rn(__fmul_rn(x, cos_t), __fmul_rn(y, sin_t)) - rho;
                    if (fabsf(s) <= hw) {
                        int p = iy * W + ix;
                        float4 tv = __ldg(&target4[p]);
                        float4 cv = canvas4[p];
                        float w = tv.w;
                        m_w += w;
                        s_tr += w * tv.x; s_tg += w * tv.y; s_tb += w * tv.z;
                        s_cr += w * cv.x; s_cg += w * cv.y; s_cb += w * cv.z;
                    }
                }
            }
        }

        s_red[0][tid] = m_w;
        s_red[1][tid] = s_tr; s_red[2][tid] = s_tg; s_red[3][tid] = s_tb;
        s_red[4][tid] = s_cr; s_red[5][tid] = s_cg; s_red[6][tid] = s_cb;
        __syncthreads();

        for (int stride = 128; stride > 0; stride >>= 1) {
            if (tid < stride) {
                for (int m = 0; m < 7; ++m) {
                    s_red[m][tid] += s_red[m][tid + stride];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            float mw = s_red[0][0];
            float cr_opt, cg_opt, cb_opt;
            if (mw > 1e-6f) {
                float inv_am = 1.0f / (alpha * mw);
                cr_opt = fminf(1.0f, fmaxf(0.0f, (s_red[1][0] - oma * s_red[4][0]) * inv_am));
                cg_opt = fminf(1.0f, fmaxf(0.0f, (s_red[2][0] - oma * s_red[5][0]) * inv_am));
                cb_opt = fminf(1.0f, fmaxf(0.0f, (s_red[3][0] - oma * s_red[6][0]) * inv_am));
            } else {
                cr_opt = picked_lines[b * 5 + 2];
                cg_opt = picked_lines[b * 5 + 3];
                cb_opt = picked_lines[b * 5 + 4];
            }
            s_rgb[0] = cr_opt;
            s_rgb[1] = cg_opt;
            s_rgb[2] = cb_opt;
            int dst = (base_step + b) * 5;
            chosen_lines[dst + 0] = rho;
            chosen_lines[dst + 1] = th;
            chosen_lines[dst + 2] = cr_opt;
            chosen_lines[dst + 3] = cg_opt;
            chosen_lines[dst + 4] = cb_opt;
        }
        __syncthreads();

        float lr = s_rgb[0], lg = s_rgb[1], lb = s_rgb[2];
        if (row_major) {
            float inv_cos = 1.0f / cos_t;
            float dx = hw * fabsf(inv_cos);
            for (int iy = tid; iy < H; iy += 256) {
                float y = ((float)iy + 0.5f) - half_h;
                float xc = (rho - y * sin_t) * inv_cos;
                int ix_min = (int)ceilf(xc - dx + half_w - 0.5f) - 1;
                int ix_max = (int)floorf(xc + dx + half_w - 0.5f) + 1;
                if (ix_min < 0) ix_min = 0;
                if (ix_max >= W) ix_max = W - 1;
                int row_off = iy * W;
                for (int ix = ix_min; ix <= ix_max; ++ix) {
                    float x = ((float)ix + 0.5f) - half_w;
                    float s = __fadd_rn(__fmul_rn(x, cos_t), __fmul_rn(y, sin_t)) - rho;
                    if (fabsf(s) <= hw) {
                        int p = row_off + ix;
                        float4 cv = canvas4[p];
                        cv.x = oma * cv.x + alpha * lr;
                        cv.y = oma * cv.y + alpha * lg;
                        cv.z = oma * cv.z + alpha * lb;
                        canvas4[p] = cv;
                    }
                }
            }
        } else {
            float inv_sin = 1.0f / sin_t;
            float dy = hw * fabsf(inv_sin);
            for (int ix = tid; ix < W; ix += 256) {
                float x = ((float)ix + 0.5f) - half_w;
                float yc = (rho - x * cos_t) * inv_sin;
                int iy_min = (int)ceilf(yc - dy + half_h - 0.5f) - 1;
                int iy_max = (int)floorf(yc + dy + half_h - 0.5f) + 1;
                if (iy_min < 0) iy_min = 0;
                if (iy_max >= H) iy_max = H - 1;
                for (int iy = iy_min; iy <= iy_max; ++iy) {
                    float y = ((float)iy + 0.5f) - half_h;
                    float s = __fadd_rn(__fmul_rn(x, cos_t), __fmul_rn(y, sin_t)) - rho;
                    if (fabsf(s) <= hw) {
                        int p = iy * W + ix;
                        float4 cv = canvas4[p];
                        cv.x = oma * cv.x + alpha * lr;
                        cv.y = oma * cv.y + alpha * lg;
                        cv.z = oma * cv.z + alpha * lb;
                        canvas4[p] = cv;
                    }
                }
            }
        }
        __syncthreads();
    }
}
"""

_INIT_MOD = None
_EXACT_APPLY_MOD = None


def _get_init_kernels():
    global _INIT_MOD, _EXACT_APPLY_MOD
    if _INIT_MOD is None:
        _INIT_MOD = cp.RawModule(code=_INIT_CUDA_SRC, options=("--use_fast_math",))
        _EXACT_APPLY_MOD = cp.RawModule(code=_INIT_CUDA_SRC)
        for n in [
            "eval_weighted_radon_kernel",
            "select_best_and_store_kernel",
            "nms_pick_batch_kernel",
            "refine_subpixel_kernel",
        ]:
            _INIT_MOD.get_function(n)
        for n in ["apply_line_by_step_kernel", "recompute_and_apply_batch_kernel"]:
            _EXACT_APPLY_MOD.get_function(n)
    return (
        _INIT_MOD.get_function("eval_weighted_radon_kernel"),
        _INIT_MOD.get_function("select_best_and_store_kernel"),
        _EXACT_APPLY_MOD.get_function("apply_line_by_step_kernel"),
        _INIT_MOD.get_function("nms_pick_batch_kernel"),
        _INIT_MOD.get_function("refine_subpixel_kernel"),
        _EXACT_APPLY_MOD.get_function("recompute_and_apply_batch_kernel"),
    )


def _ext_stream():
    return cp.cuda.Stream.from_external(torch.cuda.current_stream())


def _pack_target4(target: torch.Tensor, weight_map: torch.Tensor) -> torch.Tensor:
    H, W, _ = target.shape
    t4 = torch.empty((H, W, 4), device=target.device, dtype=torch.float32)
    t4[..., :3] = target
    t4[..., 3] = weight_map
    return t4


def _pack_canvas4(canvas: torch.Tensor) -> torch.Tensor:
    H, W, _ = canvas.shape
    c4 = torch.zeros((H, W, 4), device=canvas.device, dtype=torch.float32)
    c4[..., :3] = canvas
    return c4


@register_initializer("radon_exact")
@torch.no_grad()
def radon_exact_initializer(
    ctx: PipelineContext,
    stopper_spec=None,
    n_theta: int = 128,
    n_rho: int = 256,
    min_pixels: int = 16,
    seed: int = 42,
    log_every: int = 5000,
    **kwargs,
) -> torch.Tensor:
    """Weighted 1-line-at-a-time GPU Radon greedy with zero per-step CPU sync."""
    target = ctx.target.contiguous()
    init_canvas = ctx.init_canvas.contiguous()
    weight_map = ctx.weight_map.contiguous()
    H, W, _ = target.shape
    N = ctx.num_lines
    width = ctx.width
    alpha = ctx.alpha

    t4 = _pack_target4(target, weight_map)
    c4 = _pack_canvas4(init_canvas)

    K = n_theta * n_rho
    num_blocks = (K + 255) // 256
    gains = torch.empty(K, device=target.device, dtype=torch.float32)
    cand_lines = torch.empty((K, 5), device=target.device, dtype=torch.float32)
    block_max_val = torch.empty(num_blocks, device=target.device, dtype=torch.float32)
    block_max_idx = torch.empty(num_blocks, device=target.device, dtype=torch.int32)
    chosen = torch.empty((N, 5), device=target.device, dtype=torch.float32)

    eval_k, sel_k, apply_k, _, _, _ = _get_init_kernels()
    apply_grid = ((W + 15) // 16, (H + 15) // 16, 1)
    apply_block = (16, 16, 1)

    stopper_fn = get_stopper(stopper_spec.name) if stopper_spec is not None else None
    stopper_params = stopper_spec.params if stopper_spec is not None else {}
    stopper_state: dict = {}

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    actual_n = 0

    for step in range(N):
        th_off = float(rng.random())
        u_off = float(rng.random())
        with _ext_stream():
            eval_k(
                (num_blocks, 1, 1),
                (256, 1, 1),
                (
                    cp.asarray(t4),
                    cp.asarray(c4),
                    cp.asarray(gains),
                    cp.asarray(cand_lines),
                    cp.asarray(block_max_val),
                    cp.asarray(block_max_idx),
                    np.int32(H),
                    np.int32(W),
                    np.int32(n_theta),
                    np.int32(n_rho),
                    np.float32(width),
                    np.float32(alpha),
                    np.float32(th_off),
                    np.float32(u_off),
                    np.int32(min_pixels),
                ),
            )
            sel_k(
                (1, 1, 1),
                (256, 1, 1),
                (
                    cp.asarray(block_max_val),
                    cp.asarray(block_max_idx),
                    cp.asarray(cand_lines),
                    cp.asarray(chosen),
                    np.int32(num_blocks),
                    np.int32(step),
                ),
            )
            apply_k(
                apply_grid,
                apply_block,
                (
                    cp.asarray(c4),
                    cp.asarray(chosen),
                    np.int32(step),
                    np.int32(H),
                    np.int32(W),
                    np.float32(width),
                    np.float32(alpha),
                ),
            )

        actual_n = step + 1
        if log_every > 0 and (actual_n % log_every == 0 or actual_n == N):
            mse = ((c4[..., :3] - target) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            print(f"  [Init:radon_exact] {actual_n}/{N} | PSNR={psnr:.2f} dB | {time.perf_counter() - t0:.2f}s")

        if stopper_fn is not None and stopper_fn(
            current_n=actual_n,
            target_n=N,
            canvas=c4[..., :3],
            target=target,
            weight_map=weight_map,
            width=width,
            alpha=alpha,
            state=stopper_state,
            extra=ctx.extra,
            **stopper_params,
        ):
            break

    torch.cuda.synchronize()
    ctx.extra["init_canvas_out"] = c4[..., :3].detach().clone()
    return chosen[:actual_n]


def _default_batch_size(step: int) -> int:
    if step < 1000:
        return 4
    if step < 4000:
        return 8
    return 16


@register_initializer("radon_batch_nms")
@torch.no_grad()
def radon_batch_nms_initializer(
    ctx: PipelineContext,
    stopper_spec=None,
    n_theta: int = 128,
    n_rho: int = 256,
    r_th: int | None = None,
    r_rho: int | None = None,
    subpixel: bool = False,
    auto_grid: bool = False,
    min_pixels: int = 16,
    seed: int = 42,
    log_every: int = 5000,
    batch_schedule: tuple[int, int, int] = (4, 8, 16),
    **kwargs,
) -> torch.Tensor:
    """Weighted Sinogram NMS batch picker with live per-line optimal RGB recompute."""
    target = ctx.target.contiguous()
    init_canvas = ctx.init_canvas.contiguous()
    weight_map = ctx.weight_map.contiguous()
    H, W, _ = target.shape
    N = ctx.num_lines
    width = ctx.width
    alpha = ctx.alpha

    if auto_grid:
        g_scale = min(2.0, max(1.0, (max(H, W) / 512.0) * (1.6 / max(width, 0.6)) * 1.5))
        n_theta = int(round(128 * g_scale / 32.0)) * 32
        n_rho = int(round(256 * g_scale / 64.0)) * 64
    if r_th is None:
        r_th = max(3, int(round(5 * n_theta / 128.0)))
    if r_rho is None:
        r_rho = max(5, int(round(10 * n_rho / 256.0)))

    t4 = _pack_target4(target, weight_map)
    c4 = _pack_canvas4(init_canvas)

    K = n_theta * n_rho
    num_blocks = (K + 255) // 256
    gains = torch.empty(K, device=target.device, dtype=torch.float32)
    cand_lines = torch.empty((K, 5), device=target.device, dtype=torch.float32)
    block_max_val = torch.empty(num_blocks, device=target.device, dtype=torch.float32)
    block_max_idx = torch.empty(num_blocks, device=target.device, dtype=torch.int32)

    max_b = max(batch_schedule)
    picked_lines = torch.empty((max_b, 5), device=target.device, dtype=torch.float32)
    chosen = torch.empty((N, 5), device=target.device, dtype=torch.float32)

    eval_k, _, _, nms_k, subpix_k, recomp_apply_k = _get_init_kernels()
    stopper_fn = get_stopper(stopper_spec.name) if stopper_spec is not None else None
    stopper_params = stopper_spec.params if stopper_spec is not None else {}
    stopper_state: dict = {}

    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    step = 0
    next_log = log_every if log_every > 0 else N + 1

    while step < N:
        if step < 1000:
            bsz = batch_schedule[0]
        elif step < 4000:
            bsz = batch_schedule[1]
        else:
            bsz = batch_schedule[2]
        bsz = min(bsz, N - step)

        th_off = float(rng.random())
        u_off = float(rng.random())

        with _ext_stream():
            eval_k(
                (num_blocks, 1, 1),
                (256, 1, 1),
                (
                    cp.asarray(t4),
                    cp.asarray(c4),
                    cp.asarray(gains),
                    cp.asarray(cand_lines),
                    cp.asarray(block_max_val),
                    cp.asarray(block_max_idx),
                    np.int32(H),
                    np.int32(W),
                    np.int32(n_theta),
                    np.int32(n_rho),
                    np.float32(width),
                    np.float32(alpha),
                    np.float32(th_off),
                    np.float32(u_off),
                    np.int32(min_pixels),
                ),
            )
            nms_k(
                (1, 1, 1),
                (256, 1, 1),
                (
                    cp.asarray(gains),
                    cp.asarray(cand_lines),
                    cp.asarray(picked_lines),
                    np.int32(n_theta),
                    np.int32(n_rho),
                    np.int32(bsz),
                    np.int32(r_th),
                    np.int32(r_rho),
                ),
            )
            if subpixel:
                subpix_k(
                    (bsz, 1, 1),
                    (128, 1, 1),
                    (
                        cp.asarray(t4),
                        cp.asarray(c4),
                        cp.asarray(picked_lines),
                        np.int32(H),
                        np.int32(W),
                        np.int32(n_theta),
                        np.int32(n_rho),
                        np.float32(width),
                        np.float32(alpha),
                        np.int32(min_pixels),
                    ),
                )
            recomp_apply_k(
                (1, 1, 1),
                (256, 1, 1),
                (
                    cp.asarray(t4),
                    cp.asarray(c4),
                    cp.asarray(picked_lines),
                    cp.asarray(chosen),
                    np.int32(step),
                    np.int32(bsz),
                    np.int32(H),
                    np.int32(W),
                    np.float32(width),
                    np.float32(alpha),
                ),
            )

        step += bsz
        if log_every > 0 and (step >= next_log or step == N):
            mse = ((c4[..., :3] - target) ** 2).mean().item()
            psnr = -10.0 * math.log10(max(mse, 1e-12))
            tag = "radon_batch_nms_subpixel" if subpixel else "radon_batch_nms"
            print(f"  [Init:{tag}] {step}/{N} | PSNR={psnr:.2f} dB | {time.perf_counter() - t0:.2f}s")
            while next_log <= step:
                next_log += log_every

        if stopper_fn is not None and stopper_fn(
            current_n=step,
            target_n=N,
            canvas=c4[..., :3],
            target=target,
            weight_map=weight_map,
            width=width,
            alpha=alpha,
            state=stopper_state,
            extra=ctx.extra,
            **stopper_params,
        ):
            break

    torch.cuda.synchronize()
    ctx.extra["init_canvas_out"] = c4[..., :3].detach().clone()
    return chosen[:step]


@register_initializer("radon_batch_nms_subpixel")
@torch.no_grad()
def radon_batch_nms_subpixel_initializer(ctx: PipelineContext, **kwargs) -> torch.Tensor:
    kwargs = dict(kwargs)
    kwargs["subpixel"] = True
    return radon_batch_nms_initializer(ctx, **kwargs)


@register_initializer("radon_fine")
@torch.no_grad()
def radon_fine_initializer(ctx: PipelineContext, **kwargs) -> torch.Tensor:
    """Adaptive fine Sinogram grid + local subpixel peak refinement."""
    kwargs = dict(kwargs)
    kwargs.setdefault("auto_grid", True)
    kwargs.setdefault("subpixel", True)
    return radon_batch_nms_initializer(ctx, **kwargs)


@register_initializer("random")
@torch.no_grad()
def random_initializer(ctx: PipelineContext, seed: int = 42, **kwargs) -> torch.Tensor:
    H, W, _ = ctx.target.shape
    N = ctx.num_lines
    dev = ctx.target.device
    torch.manual_seed(seed)
    th = torch.rand(N, device=dev, dtype=torch.float32) * math.pi
    rho_max = 0.5 * W * torch.cos(th).abs() + 0.5 * H * torch.sin(th).abs()
    rho = (torch.rand(N, device=dev, dtype=torch.float32) * 2.0 - 1.0) * 0.98 * rho_max
    rgb = torch.rand((N, 3), device=dev, dtype=torch.float32)
    return torch.stack([rho, th, rgb[:, 0], rgb[:, 1], rgb[:, 2]], dim=1)


@register_initializer("inherit")
@torch.no_grad()
def inherit_initializer(
    ctx: PipelineContext,
    lines: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Warm-start initializer reusing an existing (N, 5) line tensor (e.g., previous video frame)."""
    src = lines if lines is not None else ctx.extra.get("inherit_lines")
    if src is None:
        raise ValueError("Initializer 'inherit' requires 'lines' param or ctx.extra['inherit_lines'].")
    if src.ndim != 2 or src.shape[1] != 5:
        raise ValueError(f"Initializer 'inherit' expected shape (N, 5), got {tuple(src.shape)}")
    return src.to(device=ctx.target.device, dtype=torch.float32).contiguous().clone()
