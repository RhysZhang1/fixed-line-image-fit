import os

os.environ.setdefault("CUPY_CACHE_DIR", "/tmp/cupy_cache")

import math
import time
import cupy as cp
import numpy as np
import torch
from torch.autograd import Function

_CUDA_SRC = r"""
#define CHUNK_SIZE 256
#define SUB_SIZE 16
#define MAX_SUB (CHUNK_SIZE / SUB_SIZE)

__device__ __forceinline__ float stable_sigmoid(float z) {
    if (z >= 0.0f) {
        return 1.0f / (1.0f + expf(-z));
    } else {
        float ez = expf(z);
        return ez / (1.0f + ez);
    }
}

extern "C" __global__ void hard_render_kernel(
    const float* __restrict__ init_canvas, // (H, W, 3)
    const float* __restrict__ lines,       // (N, 5): rho, theta, r, g, b
    float* __restrict__ out_canvas,        // (H, W, 3)
    int H,
    int W,
    int N,
    float width,
    float alpha,
    int y_offset,
    int full_H
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int ix = blockIdx.x * 16 + tx;
    int iy = blockIdx.y * 16 + ty;
    bool in_bounds = (ix < W) && (iy < H);

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)(y_offset + iy) + 0.5f) - 0.5f * (float)full_H;

    // Tile center and bounding radius
    float cx = ((float)(blockIdx.x * 16) + 8.0f) - 0.5f * (float)W;
    float cy = ((float)(y_offset + blockIdx.y * 16) + 8.0f) - 0.5f * (float)full_H;
    float hw = 0.5f * width;
    float tile_cull = 8.0f * 1.414213562f + 0.5f + hw;

    float cr = 0.0f, cg = 0.0f, cb = 0.0f;
    if (in_bounds) {
        int pix = (iy * W + ix) * 3;
        cr = init_canvas[pix + 0];
        cg = init_canvas[pix + 1];
        cb = init_canvas[pix + 2];
    }

    __shared__ float s_rho[CHUNK_SIZE];
    __shared__ float s_cos[CHUNK_SIZE];
    __shared__ float s_sin[CHUNK_SIZE];
    __shared__ float s_r[CHUNK_SIZE];
    __shared__ float s_g[CHUNK_SIZE];
    __shared__ float s_b[CHUNK_SIZE];
    __shared__ int s_active[CHUNK_SIZE];
    __shared__ int s_n_active;

    for (int start = 0; start < N; start += CHUNK_SIZE) {
        int count = N - start;
        if (count > CHUNK_SIZE) count = CHUNK_SIZE;

        if (tid < count) {
            int gidx = (start + tid) * 5;
            float rho = lines[gidx + 0];
            float th  = lines[gidx + 1];
            s_rho[tid] = rho;
            s_cos[tid] = cosf(th);
            s_sin[tid] = sinf(th);
            s_r[tid]   = lines[gidx + 2];
            s_g[tid]   = lines[gidx + 3];
            s_b[tid]   = lines[gidx + 4];
        }
        if (tid == 0) s_n_active = 0;
        __syncthreads();

        if (tid == 0) {
            int na = 0;
            for (int k = 0; k < count; ++k) {
                float dist_c = fabsf(cx * s_cos[k] + cy * s_sin[k] - s_rho[k]);
                if (dist_c <= tile_cull) {
                    s_active[na++] = k;
                }
            }
            s_n_active = na;
        }
        __syncthreads();

        int na = s_n_active;
        if (in_bounds) {
            for (int a_i = 0; a_i < na; ++a_i) {
                int k = s_active[a_i];
                float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                if (fabsf(s) <= hw) {
                    float oma = 1.0f - alpha;
                    cr = oma * cr + alpha * s_r[k];
                    cg = oma * cg + alpha * s_g[k];
                    cb = oma * cb + alpha * s_b[k];
                }
            }
        }
        __syncthreads();
    }

    if (in_bounds) {
        int pix = (iy * W + ix) * 3;
        out_canvas[pix + 0] = cr;
        out_canvas[pix + 1] = cg;
        out_canvas[pix + 2] = cb;
    }
}

extern "C" __global__ void soft_render_forward_kernel(
    const float* __restrict__ init_canvas, // (H, W, 3)
    const float* __restrict__ lines,       // (N, 5)
    float* __restrict__ out_canvas,        // (H, W, 3)
    float* __restrict__ ckpts,             // (num_chunks, H, W, 3) or nullptr
    int H,
    int W,
    int N,
    float width,
    float alpha,
    float tau,
    int save_ckpts,
    int y_offset,
    int full_H
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int ix = blockIdx.x * 16 + tx;
    int iy = blockIdx.y * 16 + ty;
    bool in_bounds = (ix < W) && (iy < H);

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)(y_offset + iy) + 0.5f) - 0.5f * (float)full_H;

    float cx = ((float)(blockIdx.x * 16) + 8.0f) - 0.5f * (float)W;
    float cy = ((float)(y_offset + blockIdx.y * 16) + 8.0f) - 0.5f * (float)full_H;
    float hw = 0.5f * width;
    float r_eff = hw + 16.0f * tau;
    float tile_cull = 8.0f * 1.414213562f + 0.5f + r_eff;
    float inv_tau = 1.0f / tau;

    float cr = 0.0f, cg = 0.0f, cb = 0.0f;
    if (in_bounds) {
        int pix = (iy * W + ix) * 3;
        cr = init_canvas[pix + 0];
        cg = init_canvas[pix + 1];
        cb = init_canvas[pix + 2];
    }

    __shared__ float s_rho[CHUNK_SIZE];
    __shared__ float s_cos[CHUNK_SIZE];
    __shared__ float s_sin[CHUNK_SIZE];
    __shared__ float s_r[CHUNK_SIZE];
    __shared__ float s_g[CHUNK_SIZE];
    __shared__ float s_b[CHUNK_SIZE];
    __shared__ int s_active[CHUNK_SIZE];
    __shared__ int s_n_active;

    int hw_stride = H * W * 3;
    int pix_off = (iy * W + ix) * 3;

    int chunk_idx = 0;
    for (int start = 0; start < N; start += CHUNK_SIZE, ++chunk_idx) {
        if (save_ckpts && in_bounds) {
            int c_off = chunk_idx * hw_stride + pix_off;
            ckpts[c_off + 0] = cr;
            ckpts[c_off + 1] = cg;
            ckpts[c_off + 2] = cb;
        }

        int count = N - start;
        if (count > CHUNK_SIZE) count = CHUNK_SIZE;

        if (tid < count) {
            int gidx = (start + tid) * 5;
            float rho = lines[gidx + 0];
            float th  = lines[gidx + 1];
            s_rho[tid] = rho;
            s_cos[tid] = cosf(th);
            s_sin[tid] = sinf(th);
            s_r[tid]   = lines[gidx + 2];
            s_g[tid]   = lines[gidx + 3];
            s_b[tid]   = lines[gidx + 4];
        }
        if (tid == 0) s_n_active = 0;
        __syncthreads();

        if (tid == 0) {
            int na = 0;
            for (int k = 0; k < count; ++k) {
                float dist_c = fabsf(cx * s_cos[k] + cy * s_sin[k] - s_rho[k]);
                if (dist_c <= tile_cull) {
                    s_active[na++] = k;
                }
            }
            s_n_active = na;
        }
        __syncthreads();

        int na = s_n_active;
        if (in_bounds) {
            for (int a_i = 0; a_i < na; ++a_i) {
                int k = s_active[a_i];
                float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                float d = sqrtf(s * s + 1e-8f);
                float z = (hw - d) * inv_tau;
                float m = stable_sigmoid(z);
                float a = alpha * m;
                float oma = 1.0f - a;
                cr = oma * cr + a * s_r[k];
                cg = oma * cg + a * s_g[k];
                cb = oma * cb + a * s_b[k];
            }
        }
        __syncthreads();
    }

    if (in_bounds) {
        out_canvas[pix_off + 0] = cr;
        out_canvas[pix_off + 1] = cg;
        out_canvas[pix_off + 2] = cb;
    }
}

extern "C" __global__ void soft_render_backward_kernel(
    const float* __restrict__ lines,           // (N, 5)
    const float* __restrict__ ckpts,           // (num_chunks, H, W, 3)
    const float* __restrict__ grad_out,        // (H, W, 3)
    float* __restrict__ grad_init_canvas,      // (H, W, 3)
    float* __restrict__ grad_lines,            // (N, 5) zero-initialized
    int H,
    int W,
    int N,
    int num_chunks,
    float width,
    float alpha,
    float tau,
    int y_offset,
    int full_H
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int ix = blockIdx.x * 16 + tx;
    int iy = blockIdx.y * 16 + ty;
    bool in_bounds = (ix < W) && (iy < H);

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)(y_offset + iy) + 0.5f) - 0.5f * (float)full_H;

    float cx = ((float)(blockIdx.x * 16) + 8.0f) - 0.5f * (float)W;
    float cy = ((float)(y_offset + blockIdx.y * 16) + 8.0f) - 0.5f * (float)full_H;
    float hw = 0.5f * width;
    float r_eff = hw + 16.0f * tau;
    float tile_cull = 8.0f * 1.414213562f + 0.5f + r_eff;
    float inv_tau = 1.0f / tau;

    int hw_stride = H * W * 3;
    int pix_off = (iy * W + ix) * 3;

    float gr = 0.0f, gg = 0.0f, gb = 0.0f;
    if (in_bounds) {
        gr = grad_out[pix_off + 0];
        gg = grad_out[pix_off + 1];
        gb = grad_out[pix_off + 2];
    }

    __shared__ float s_rho[CHUNK_SIZE];
    __shared__ float s_cos[CHUNK_SIZE];
    __shared__ float s_sin[CHUNK_SIZE];
    __shared__ float s_r[CHUNK_SIZE];
    __shared__ float s_g[CHUNK_SIZE];
    __shared__ float s_b[CHUNK_SIZE];
    __shared__ int s_active[CHUNK_SIZE];
    __shared__ int s_n_active;
    __shared__ float s_red[5][256];

    for (int chunk_idx = num_chunks - 1; chunk_idx >= 0; --chunk_idx) {
        int start = chunk_idx * CHUNK_SIZE;
        int count = N - start;
        if (count > CHUNK_SIZE) count = CHUNK_SIZE;

        if (tid < count) {
            int gidx = (start + tid) * 5;
            float rho = lines[gidx + 0];
            float th  = lines[gidx + 1];
            s_rho[tid] = rho;
            s_cos[tid] = cosf(th);
            s_sin[tid] = sinf(th);
            s_r[tid]   = lines[gidx + 2];
            s_g[tid]   = lines[gidx + 3];
            s_b[tid]   = lines[gidx + 4];
        }
        if (tid == 0) s_n_active = 0;
        __syncthreads();

        if (tid == 0) {
            int na = 0;
            for (int k = 0; k < count; ++k) {
                float dist_c = fabsf(cx * s_cos[k] + cy * s_sin[k] - s_rho[k]);
                if (dist_c <= tile_cull) {
                    s_active[na++] = k;
                }
            }
            s_n_active = na;
        }
        __syncthreads();

        int na = s_n_active;
        if (na == 0) {
            __syncthreads();
            continue;
        }

        float cr = 0.0f, cg = 0.0f, cb = 0.0f;
        if (in_bounds) {
            int c_off = chunk_idx * hw_stride + pix_off;
            cr = ckpts[c_off + 0];
            cg = ckpts[c_off + 1];
            cb = ckpts[c_off + 2];
        }

        float sub_r[MAX_SUB];
        float sub_g[MAX_SUB];
        float sub_b[MAX_SUB];

        int n_sub = (na + SUB_SIZE - 1) / SUB_SIZE;

        // Forward over active lines in chunk to record sub-block start colors
        if (in_bounds) {
            for (int sb = 0; sb < n_sub; ++sb) {
                sub_r[sb] = cr;
                sub_g[sb] = cg;
                sub_b[sb] = cb;
                int j_start = sb * SUB_SIZE;
                int j_end = j_start + SUB_SIZE;
                if (j_end > na) j_end = na;
                for (int j = j_start; j < j_end; ++j) {
                    int k = s_active[j];
                    float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                    float d = sqrtf(s * s + 1e-8f);
                    float z = (hw - d) * inv_tau;
                    float m = stable_sigmoid(z);
                    float a = alpha * m;
                    float oma = 1.0f - a;
                    cr = oma * cr + a * s_r[k];
                    cg = oma * cg + a * s_g[k];
                    cb = oma * cb + a * s_b[k];
                }
            }
        }

        // Reverse over sub-blocks
        float lr[SUB_SIZE], lg[SUB_SIZE], lb[SUB_SIZE], la[SUB_SIZE];
        for (int sb = n_sub - 1; sb >= 0; --sb) {
            int j_start = sb * SUB_SIZE;
            int j_end = j_start + SUB_SIZE;
            if (j_end > na) j_end = na;
            int sub_len = j_end - j_start;

            if (in_bounds) {
                cr = sub_r[sb];
                cg = sub_g[sb];
                cb = sub_b[sb];
                for (int j = 0; j < sub_len; ++j) {
                    lr[j] = cr;
                    lg[j] = cg;
                    lb[j] = cb;
                    int k = s_active[j_start + j];
                    float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                    float d = sqrtf(s * s + 1e-8f);
                    float z = (hw - d) * inv_tau;
                    float m = stable_sigmoid(z);
                    float a = alpha * m;
                    la[j] = a;
                    float oma = 1.0f - a;
                    cr = oma * cr + a * s_r[k];
                    cg = oma * cg + a * s_g[k];
                    cb = oma * cb + a * s_b[k];
                }
            }

            for (int j = sub_len - 1; j >= 0; --j) {
                int k = s_active[j_start + j];
                float g_rho = 0.0f, g_th = 0.0f, g_lr = 0.0f, g_lg = 0.0f, g_lb = 0.0f;

                if (in_bounds) {
                    float a = la[j];
                    float cos_t = s_cos[k];
                    float sin_t = s_sin[k];
                    float s = x * cos_t + y * sin_t - s_rho[k];
                    float d = sqrtf(s * s + 1e-8f);
                    float z = (hw - d) * inv_tau;
                    float m = stable_sigmoid(z);

                    g_lr = a * gr;
                    g_lg = a * gg;
                    g_lb = a * gb;

                    float g_a = gr * (s_r[k] - lr[j]) + gg * (s_g[k] - lg[j]) + gb * (s_b[k] - lb[j]);
                    float g_d = -(alpha * m * (1.0f - m) * inv_tau) * g_a;
                    float g_s = g_d * (s / d);
                    g_rho = -g_s;
                    g_th  = g_s * (-x * sin_t + y * cos_t);

                    float oma = 1.0f - a;
                    gr *= oma;
                    gg *= oma;
                    gb *= oma;
                }

                s_red[0][tid] = g_rho;
                s_red[1][tid] = g_th;
                s_red[2][tid] = g_lr;
                s_red[3][tid] = g_lg;
                s_red[4][tid] = g_lb;
                __syncthreads();

                for (int stride = 128; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        s_red[0][tid] += s_red[0][tid + stride];
                        s_red[1][tid] += s_red[1][tid + stride];
                        s_red[2][tid] += s_red[2][tid + stride];
                        s_red[3][tid] += s_red[3][tid + stride];
                        s_red[4][tid] += s_red[4][tid + stride];
                    }
                    __syncthreads();
                }

                if (tid == 0) {
                    int gidx = (start + k) * 5;
                    atomicAdd(&grad_lines[gidx + 0], s_red[0][0]);
                    atomicAdd(&grad_lines[gidx + 1], s_red[1][0]);
                    atomicAdd(&grad_lines[gidx + 2], s_red[2][0]);
                    atomicAdd(&grad_lines[gidx + 3], s_red[3][0]);
                    atomicAdd(&grad_lines[gidx + 4], s_red[4][0]);
                }
                __syncthreads();
            }
        }
    }

    if (in_bounds) {
        grad_init_canvas[pix_off + 0] = gr;
        grad_init_canvas[pix_off + 1] = gg;
        grad_init_canvas[pix_off + 2] = gb;
    }
}

extern "C" __global__ void hard_color_backward_kernel(
    const float* __restrict__ geom,            // (N, 2): rho, theta
    const float* __restrict__ grad_out,        // (H, W, 3)
    float* __restrict__ grad_init_canvas,      // (H, W, 3)
    float* __restrict__ grad_rgb,              // (N, 3) zero-initialized
    int H,
    int W,
    int N,
    int num_chunks,
    float width,
    float alpha,
    int y_offset,
    int full_H
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int ix = blockIdx.x * 16 + tx;
    int iy = blockIdx.y * 16 + ty;
    bool in_bounds = (ix < W) && (iy < H);

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)(y_offset + iy) + 0.5f) - 0.5f * (float)full_H;

    float cx = ((float)(blockIdx.x * 16) + 8.0f) - 0.5f * (float)W;
    float cy = ((float)(y_offset + blockIdx.y * 16) + 8.0f) - 0.5f * (float)full_H;
    float hw = 0.5f * width;
    float tile_cull = 8.0f * 1.414213562f + 0.5f + hw;

    int pix_off = (iy * W + ix) * 3;
    float gr = 0.0f, gg = 0.0f, gb = 0.0f;
    if (in_bounds) {
        gr = grad_out[pix_off + 0];
        gg = grad_out[pix_off + 1];
        gb = grad_out[pix_off + 2];
    }

    __shared__ float s_rho[CHUNK_SIZE];
    __shared__ float s_cos[CHUNK_SIZE];
    __shared__ float s_sin[CHUNK_SIZE];
    __shared__ int s_active[CHUNK_SIZE];
    __shared__ int s_n_active;
    __shared__ float s_red[3][256];

    float oma = 1.0f - alpha;

    for (int chunk_idx = num_chunks - 1; chunk_idx >= 0; --chunk_idx) {
        int start = chunk_idx * CHUNK_SIZE;
        int count = N - start;
        if (count > CHUNK_SIZE) count = CHUNK_SIZE;

        if (tid < count) {
            int gidx = (start + tid) * 2;
            float rho = geom[gidx + 0];
            float th  = geom[gidx + 1];
            s_rho[tid] = rho;
            s_cos[tid] = cosf(th);
            s_sin[tid] = sinf(th);
        }
        if (tid == 0) s_n_active = 0;
        __syncthreads();

        if (tid == 0) {
            int na = 0;
            for (int k = 0; k < count; ++k) {
                float dist_c = fabsf(cx * s_cos[k] + cy * s_sin[k] - s_rho[k]);
                if (dist_c <= tile_cull) {
                    s_active[na++] = k;
                }
            }
            s_n_active = na;
        }
        __syncthreads();

        int na = s_n_active;
        for (int a_i = na - 1; a_i >= 0; --a_i) {
            int k = s_active[a_i];
            float g_lr = 0.0f, g_lg = 0.0f, g_lb = 0.0f;
            if (in_bounds) {
                float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                if (fabsf(s) <= hw) {
                    g_lr = alpha * gr;
                    g_lg = alpha * gg;
                    g_lb = alpha * gb;
                    gr *= oma;
                    gg *= oma;
                    gb *= oma;
                }
            }

            s_red[0][tid] = g_lr;
            s_red[1][tid] = g_lg;
            s_red[2][tid] = g_lb;
            __syncthreads();

            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    s_red[0][tid] += s_red[0][tid + stride];
                    s_red[1][tid] += s_red[1][tid + stride];
                    s_red[2][tid] += s_red[2][tid + stride];
                }
                __syncthreads();
            }

            if (tid == 0) {
                int oidx = (start + k) * 3;
                atomicAdd(&grad_rgb[oidx + 0], s_red[0][0]);
                atomicAdd(&grad_rgb[oidx + 1], s_red[1][0]);
                atomicAdd(&grad_rgb[oidx + 2], s_red[2][0]);
            }
            __syncthreads();
        }
        __syncthreads();
    }

    if (in_bounds) {
        grad_init_canvas[pix_off + 0] = gr;
        grad_init_canvas[pix_off + 1] = gg;
        grad_init_canvas[pix_off + 2] = gb;
    }
}

extern "C" __global__ void count_hard_hits_kernel(
    const float* __restrict__ lines, // (N, 5)
    int* __restrict__ total_hits,    // (H, W)
    int H,
    int W,
    int N,
    float width
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int ix = blockIdx.x * 16 + tx;
    int iy = blockIdx.y * 16 + ty;
    bool in_bounds = (ix < W) && (iy < H);

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)iy + 0.5f) - 0.5f * (float)H;
    float cx = ((float)(blockIdx.x * 16) + 8.0f) - 0.5f * (float)W;
    float cy = ((float)(blockIdx.y * 16) + 8.0f) - 0.5f * (float)H;
    float hw = 0.5f * width;
    float tile_cull = 8.0f * 1.414213562f + 0.5f + hw;

    int hits = 0;

    __shared__ float s_rho[CHUNK_SIZE];
    __shared__ float s_cos[CHUNK_SIZE];
    __shared__ float s_sin[CHUNK_SIZE];
    __shared__ int s_active[CHUNK_SIZE];
    __shared__ int s_n_active;

    for (int start = 0; start < N; start += CHUNK_SIZE) {
        int count = N - start;
        if (count > CHUNK_SIZE) count = CHUNK_SIZE;

        if (tid < count) {
            int gidx = (start + tid) * 5;
            float rho = lines[gidx + 0];
            float th  = lines[gidx + 1];
            s_rho[tid] = rho;
            s_cos[tid] = cosf(th);
            s_sin[tid] = sinf(th);
        }
        if (tid == 0) s_n_active = 0;
        __syncthreads();

        if (tid == 0) {
            int na = 0;
            for (int k = 0; k < count; ++k) {
                float dist_c = fabsf(cx * s_cos[k] + cy * s_sin[k] - s_rho[k]);
                if (dist_c <= tile_cull) {
                    s_active[na++] = k;
                }
            }
            s_n_active = na;
        }
        __syncthreads();

        int na = s_n_active;
        if (in_bounds) {
            for (int a_i = 0; a_i < na; ++a_i) {
                int k = s_active[a_i];
                float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                if (fabsf(s) <= hw) {
                    hits += 1;
                }
            }
        }
        __syncthreads();
    }

    if (in_bounds) {
        total_hits[iy * W + ix] = hits;
    }
}

extern "C" __global__ void line_contribution_score_kernel(
    const float* __restrict__ init_canvas, // (H, W, 3)
    const float* __restrict__ lines,       // (N, 5)
    const float* __restrict__ weight_map,  // (H, W)
    const int* __restrict__ total_hits,    // (H, W)
    float* __restrict__ scores,            // (N,) zero-initialized
    int H,
    int W,
    int N,
    float width,
    float alpha
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int ix = blockIdx.x * 16 + tx;
    int iy = blockIdx.y * 16 + ty;
    bool in_bounds = (ix < W) && (iy < H);

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)iy + 0.5f) - 0.5f * (float)H;
    float cx = ((float)(blockIdx.x * 16) + 8.0f) - 0.5f * (float)W;
    float cy = ((float)(blockIdx.y * 16) + 8.0f) - 0.5f * (float)H;
    float hw = 0.5f * width;
    float tile_cull = 8.0f * 1.414213562f + 0.5f + hw;

    float cr = 0.0f, cg = 0.0f, cb = 0.0f;
    float w_pix = 0.0f;
    int rem_hits = 0;
    if (in_bounds) {
        int pix_idx = iy * W + ix;
        int pix = pix_idx * 3;
        cr = init_canvas[pix + 0];
        cg = init_canvas[pix + 1];
        cb = init_canvas[pix + 2];
        w_pix = weight_map[pix_idx];
        rem_hits = total_hits[pix_idx];
    }

    __shared__ float s_rho[CHUNK_SIZE];
    __shared__ float s_cos[CHUNK_SIZE];
    __shared__ float s_sin[CHUNK_SIZE];
    __shared__ float s_r[CHUNK_SIZE];
    __shared__ float s_g[CHUNK_SIZE];
    __shared__ float s_b[CHUNK_SIZE];
    __shared__ int s_active[CHUNK_SIZE];
    __shared__ int s_n_active;
    __shared__ float s_red1[256];

    float oma = 1.0f - alpha;

    for (int start = 0; start < N; start += CHUNK_SIZE) {
        int count = N - start;
        if (count > CHUNK_SIZE) count = CHUNK_SIZE;

        if (tid < count) {
            int gidx = (start + tid) * 5;
            float rho = lines[gidx + 0];
            float th  = lines[gidx + 1];
            s_rho[tid] = rho;
            s_cos[tid] = cosf(th);
            s_sin[tid] = sinf(th);
            s_r[tid]   = lines[gidx + 2];
            s_g[tid]   = lines[gidx + 3];
            s_b[tid]   = lines[gidx + 4];
        }
        if (tid == 0) s_n_active = 0;
        __syncthreads();

        if (tid == 0) {
            int na = 0;
            for (int k = 0; k < count; ++k) {
                float dist_c = fabsf(cx * s_cos[k] + cy * s_sin[k] - s_rho[k]);
                if (dist_c <= tile_cull) {
                    s_active[na++] = k;
                }
            }
            s_n_active = na;
        }
        __syncthreads();

        int na = s_n_active;
        for (int a_i = 0; a_i < na; ++a_i) {
            int k = s_active[a_i];
            float contrib = 0.0f;
            if (in_bounds) {
                float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                if (fabsf(s) <= hw) {
                    rem_hits -= 1;
                    float T = (rem_hits <= 0) ? 1.0f : powf(oma, (float)rem_hits);
                    contrib = w_pix * T * alpha * (fabsf(s_r[k] - cr) + fabsf(s_g[k] - cg) + fabsf(s_b[k] - cb));
                    cr = oma * cr + alpha * s_r[k];
                    cg = oma * cg + alpha * s_g[k];
                    cb = oma * cb + alpha * s_b[k];
                }
            }

            s_red1[tid] = contrib;
            __syncthreads();

            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    s_red1[tid] += s_red1[tid + stride];
                }
                __syncthreads();
            }

            if (tid == 0) {
                atomicAdd(&scores[start + k], s_red1[0]);
            }
            __syncthreads();
        }
        __syncthreads();
    }
}

extern "C" __global__ void line_exact_utility_kernel(
    const float* __restrict__ init_canvas,  // (H, W, 3)
    const float* __restrict__ final_canvas, // (H, W, 3)
    const float* __restrict__ target,       // (H, W, 3)
    const float* __restrict__ lines,        // (N, 5)
    const float* __restrict__ weight_map,   // (H, W)
    const int* __restrict__ total_hits,     // (H, W)
    float* __restrict__ scores,             // (N,) zero-initialized
    int H,
    int W,
    int N,
    float width,
    float alpha
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int ix = blockIdx.x * 16 + tx;
    int iy = blockIdx.y * 16 + ty;
    bool in_bounds = (ix < W) && (iy < H);

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)iy + 0.5f) - 0.5f * (float)H;
    float cx = ((float)(blockIdx.x * 16) + 8.0f) - 0.5f * (float)W;
    float cy = ((float)(blockIdx.y * 16) + 8.0f) - 0.5f * (float)H;
    float hw = 0.5f * width;
    float tile_cull = 8.0f * 1.414213562f + 0.5f + hw;

    float cr = 0.0f, cg = 0.0f, cb = 0.0f;
    float rr = 0.0f, rg = 0.0f, rb = 0.0f;
    float w_pix = 0.0f;
    int rem_hits = 0;
    if (in_bounds) {
        int pix_idx = iy * W + ix;
        int pix = pix_idx * 3;
        cr = init_canvas[pix + 0];
        cg = init_canvas[pix + 1];
        cb = init_canvas[pix + 2];
        rr = final_canvas[pix + 0] - target[pix + 0];
        rg = final_canvas[pix + 1] - target[pix + 1];
        rb = final_canvas[pix + 2] - target[pix + 2];
        w_pix = weight_map[pix_idx];
        rem_hits = total_hits[pix_idx];
    }

    __shared__ float s_rho[CHUNK_SIZE];
    __shared__ float s_cos[CHUNK_SIZE];
    __shared__ float s_sin[CHUNK_SIZE];
    __shared__ float s_r[CHUNK_SIZE];
    __shared__ float s_g[CHUNK_SIZE];
    __shared__ float s_b[CHUNK_SIZE];
    __shared__ int s_active[CHUNK_SIZE];
    __shared__ int s_n_active;
    __shared__ float s_red1[256];

    float oma = 1.0f - alpha;

    for (int start = 0; start < N; start += CHUNK_SIZE) {
        int count = N - start;
        if (count > CHUNK_SIZE) count = CHUNK_SIZE;

        if (tid < count) {
            int gidx = (start + tid) * 5;
            float rho = lines[gidx + 0];
            float th  = lines[gidx + 1];
            s_rho[tid] = rho;
            s_cos[tid] = cosf(th);
            s_sin[tid] = sinf(th);
            s_r[tid]   = lines[gidx + 2];
            s_g[tid]   = lines[gidx + 3];
            s_b[tid]   = lines[gidx + 4];
        }
        if (tid == 0) s_n_active = 0;
        __syncthreads();

        if (tid == 0) {
            int na = 0;
            for (int k = 0; k < count; ++k) {
                float dist_c = fabsf(cx * s_cos[k] + cy * s_sin[k] - s_rho[k]);
                if (dist_c <= tile_cull) {
                    s_active[na++] = k;
                }
            }
            s_n_active = na;
        }
        __syncthreads();

        int na = s_n_active;
        for (int a_i = 0; a_i < na; ++a_i) {
            int k = s_active[a_i];
            float util = 0.0f;
            if (in_bounds) {
                float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                if (fabsf(s) <= hw) {
                    rem_hits -= 1;
                    float T = (rem_hits <= 0) ? 1.0f : powf(oma, (float)rem_hits);
                    float scale = -T * alpha;
                    float dr = scale * (s_r[k] - cr);
                    float dg = scale * (s_g[k] - cg);
                    float db = scale * (s_b[k] - cb);
                    util = w_pix * (2.0f * (rr * dr + rg * dg + rb * db) + (dr * dr + dg * dg + db * db));
                    cr = oma * cr + alpha * s_r[k];
                    cg = oma * cg + alpha * s_g[k];
                    cb = oma * cb + alpha * s_b[k];
                }
            }

            s_red1[tid] = util;
            __syncthreads();

            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    s_red1[tid] += s_red1[tid + stride];
                }
                __syncthreads();
            }

            if (tid == 0) {
                atomicAdd(&scores[start + k], s_red1[0]);
            }
            __syncthreads();
        }
        __syncthreads();
    }
}

extern "C" __global__ void line_priority_stats_kernel(
    const float* __restrict__ target,     // (H, W, 3)
    const float* __restrict__ lines,      // (N, 5)
    const float* __restrict__ weight_map, // (H, W)
    float* __restrict__ out_cnt,          // (N,) zero-initialized
    float* __restrict__ out_w,            // (N,) zero-initialized
    float* __restrict__ out_w_err,        // (N,) zero-initialized
    int H,
    int W,
    int N,
    float width
) {
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int tid = ty * 16 + tx;
    int ix = blockIdx.x * 16 + tx;
    int iy = blockIdx.y * 16 + ty;
    bool in_bounds = (ix < W) && (iy < H);

    float x = ((float)ix + 0.5f) - 0.5f * (float)W;
    float y = ((float)iy + 0.5f) - 0.5f * (float)H;
    float cx = ((float)(blockIdx.x * 16) + 8.0f) - 0.5f * (float)W;
    float cy = ((float)(blockIdx.y * 16) + 8.0f) - 0.5f * (float)H;
    float hw = 0.5f * width;
    float tile_cull = 8.0f * 1.414213562f + 0.5f + hw;

    float tr = 0.0f, tg = 0.0f, tb = 0.0f, w_pix = 0.0f;
    if (in_bounds) {
        int pix_idx = iy * W + ix;
        int pix = pix_idx * 3;
        tr = target[pix + 0];
        tg = target[pix + 1];
        tb = target[pix + 2];
        w_pix = weight_map[pix_idx];
    }

    __shared__ float s_rho[CHUNK_SIZE];
    __shared__ float s_cos[CHUNK_SIZE];
    __shared__ float s_sin[CHUNK_SIZE];
    __shared__ float s_r[CHUNK_SIZE];
    __shared__ float s_g[CHUNK_SIZE];
    __shared__ float s_b[CHUNK_SIZE];
    __shared__ int s_active[CHUNK_SIZE];
    __shared__ int s_n_active;
    __shared__ float s_red[3][256];

    for (int start = 0; start < N; start += CHUNK_SIZE) {
        int count = N - start;
        if (count > CHUNK_SIZE) count = CHUNK_SIZE;

        if (tid < count) {
            int gidx = (start + tid) * 5;
            float rho = lines[gidx + 0];
            float th  = lines[gidx + 1];
            s_rho[tid] = rho;
            s_cos[tid] = cosf(th);
            s_sin[tid] = sinf(th);
            s_r[tid]   = lines[gidx + 2];
            s_g[tid]   = lines[gidx + 3];
            s_b[tid]   = lines[gidx + 4];
        }
        if (tid == 0) s_n_active = 0;
        __syncthreads();

        if (tid == 0) {
            int na = 0;
            for (int k = 0; k < count; ++k) {
                float dist_c = fabsf(cx * s_cos[k] + cy * s_sin[k] - s_rho[k]);
                if (dist_c <= tile_cull) {
                    s_active[na++] = k;
                }
            }
            s_n_active = na;
        }
        __syncthreads();

        int na = s_n_active;
        for (int a_i = 0; a_i < na; ++a_i) {
            int k = s_active[a_i];
            float c_v = 0.0f, w_v = 0.0f, e_v = 0.0f;
            if (in_bounds) {
                float s = __fadd_rn(__fmul_rn(x, s_cos[k]), __fmul_rn(y, s_sin[k])) - s_rho[k];
                if (fabsf(s) <= hw) {
                    c_v = 1.0f;
                    w_v = w_pix;
                    e_v = w_pix * (fabsf(s_r[k] - tr) + fabsf(s_g[k] - tg) + fabsf(s_b[k] - tb)) * (1.0f / 3.0f);
                }
            }

            s_red[0][tid] = c_v;
            s_red[1][tid] = w_v;
            s_red[2][tid] = e_v;
            __syncthreads();

            for (int stride = 128; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    s_red[0][tid] += s_red[0][tid + stride];
                    s_red[1][tid] += s_red[1][tid + stride];
                    s_red[2][tid] += s_red[2][tid + stride];
                }
                __syncthreads();
            }

            if (tid == 0) {
                int oidx = start + k;
                atomicAdd(&out_cnt[oidx], s_red[0][0]);
                atomicAdd(&out_w[oidx], s_red[1][0]);
                atomicAdd(&out_w_err[oidx], s_red[2][0]);
            }
            __syncthreads();
        }
        __syncthreads();
    }
}
"""

_CHUNK_SIZE = 256
_MAX_CKPT_BYTES = 256 * 1024 * 1024
_MAX_HARD_COLOR_BYTES = 128 * 1024 * 1024
_MOD = None
_HARD_MOD = None


def _get_kernels():
    global _MOD, _HARD_MOD
    if _MOD is None:
        _HARD_MOD = cp.RawModule(code=_CUDA_SRC)
        _HARD_MOD.get_function("hard_render_kernel")
        _HARD_MOD.get_function("hard_color_backward_kernel")
        _HARD_MOD.get_function("count_hard_hits_kernel")
        _HARD_MOD.get_function("line_contribution_score_kernel")
        _HARD_MOD.get_function("line_exact_utility_kernel")
        _HARD_MOD.get_function("line_priority_stats_kernel")
        _MOD = cp.RawModule(code=_CUDA_SRC, options=("--use_fast_math",))
        _MOD.get_function("soft_render_forward_kernel")
        _MOD.get_function("soft_render_backward_kernel")
    return (
        _HARD_MOD.get_function("hard_render_kernel"),
        _MOD.get_function("soft_render_forward_kernel"),
        _MOD.get_function("soft_render_backward_kernel"),
    )


def _get_hard_extra_kernels():
    _get_kernels()
    return (
        _HARD_MOD.get_function("hard_color_backward_kernel"),
        _HARD_MOD.get_function("count_hard_hits_kernel"),
        _HARD_MOD.get_function("line_contribution_score_kernel"),
    )


def _get_phase6_kernels():
    _get_kernels()
    return (
        _HARD_MOD.get_function("line_exact_utility_kernel"),
        _HARD_MOD.get_function("line_priority_stats_kernel"),
    )


def _ext_stream():
    return cp.cuda.Stream.from_external(torch.cuda.current_stream())


def _as_cp(t: torch.Tensor):
    return cp.asarray(t.detach())


def hard_render_lines(
    init_canvas: torch.Tensor,
    lines: torch.Tensor,
    width: float,
    alpha: float,
) -> torch.Tensor:
    """Strict pure hard-cutoff alpha compositing: |s| <= width / 2."""
    assert init_canvas.is_cuda and init_canvas.dtype == torch.float32
    assert lines.is_cuda and lines.dtype == torch.float32
    init_canvas = init_canvas.contiguous()
    lines = lines.contiguous()
    H, W, C = init_canvas.shape
    assert C == 3 and lines.ndim == 2 and lines.shape[1] == 5
    N = lines.shape[0]
    if N == 0:
        return init_canvas.clone()

    out = torch.empty_like(init_canvas)
    hard_k, _, _ = _get_kernels()
    grid = ((W + 15) // 16, (H + 15) // 16, 1)
    block = (16, 16, 1)
    with _ext_stream():
        hard_k(
            grid,
            block,
            (
                _as_cp(init_canvas),
                _as_cp(lines),
                _as_cp(out),
                np.int32(H),
                np.int32(W),
                np.int32(N),
                np.float32(width),
                np.float32(alpha),
                np.int32(0),
                np.int32(H),
            ),
        )
    return out


@torch.no_grad()
def hard_render_lines_striped(
    lines: torch.Tensor,
    H: int,
    W: int,
    width: float,
    alpha: float,
    bg_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0),
    strip_h: int = 512,
) -> np.ndarray:
    """Low-VRAM striped strict pure hard-cutoff render directly into a uint8 (H, W, 3) NumPy array."""
    out_u8 = np.empty((H, W, 3), dtype=np.uint8)
    lines = lines.contiguous()
    N = lines.shape[0]
    if N == 0:
        bg_u8 = np.clip(np.array(bg_rgb, dtype=np.float32) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        out_u8[:, :] = bg_u8
        return out_u8

    assert lines.is_cuda and lines.dtype == torch.float32 and lines.ndim == 2 and lines.shape[1] == 5
    hard_k, _, _ = _get_kernels()
    sh_max = min(strip_h, H)
    init_strip = (
        torch.tensor(bg_rgb, device=lines.device, dtype=torch.float32)
        .view(1, 1, 3)
        .expand(sh_max, W, 3)
        .contiguous()
    )
    out_strip = torch.empty((sh_max, W, 3), device=lines.device, dtype=torch.float32)
    block = (16, 16, 1)

    for y0 in range(0, H, strip_h):
        sh = min(strip_h, H - y0)
        grid = ((W + 15) // 16, (sh + 15) // 16, 1)
        with _ext_stream():
            hard_k(
                grid,
                block,
                (
                    _as_cp(init_strip[:sh]),
                    _as_cp(lines),
                    _as_cp(out_strip[:sh]),
                    np.int32(sh),
                    np.int32(W),
                    np.int32(N),
                    np.float32(width),
                    np.float32(alpha),
                    np.int32(y0),
                    np.int32(H),
                ),
            )
        arr = (torch.clamp(out_strip[:sh], 0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
        out_u8[y0 : y0 + sh] = arr

    return out_u8


@torch.no_grad()
def scale_lines_to_resolution(
    lines: torch.Tensor,
    src_w: int,
    src_h: int,
    dst_w: int,
    dst_h: int,
    src_line_width: float,
    warn_anisotropic: bool = True,
) -> tuple[torch.Tensor, float]:
    """Losslessly affine-transform centered [rho, theta, R, G, B] lines from (src_w, src_h) to (dst_w, dst_h)."""
    s_x = float(dst_w) / float(src_w)
    s_y = float(dst_h) / float(src_h)
    if warn_anisotropic and abs(s_x / max(s_y, 1e-12) - 1.0) > 0.02:
        print(
            f"  [Warn:scale_lines_to_resolution] Non-uniform scaling ({src_w}x{src_h} -> {dst_w}x{dst_h}, "
            f"s_x={s_x:.4f}, s_y={s_y:.4f}): scalar line_width approximates angle-dependent width via sqrt(s_x*s_y)."
        )
    dst_line_width = float(src_line_width) * math.sqrt(s_x * s_y)
    if lines.shape[0] == 0:
        return lines.clone(), dst_line_width

    rho = lines[:, 0].to(torch.float64)
    th = lines[:, 1].to(torch.float64)
    nx = torch.cos(th) / s_x
    ny = torch.sin(th) / s_y
    norm = torch.hypot(nx, ny).clamp_min(1e-12)
    th_dst = torch.atan2(ny, nx)
    rho_dst = rho / norm

    neg = th_dst < 0.0
    th_dst = torch.where(neg, th_dst + math.pi, th_dst)
    rho_dst = torch.where(neg, -rho_dst, rho_dst)

    over = th_dst >= math.pi
    th_dst = torch.where(over, th_dst - math.pi, th_dst)
    rho_dst = torch.where(over, -rho_dst, rho_dst)

    out = torch.cat([rho_dst.to(torch.float32).unsqueeze(1), th_dst.to(torch.float32).unsqueeze(1), lines[:, 2:5]], dim=1)
    return out.contiguous(), dst_line_width


class SoftLineRenderFn(Function):
    @staticmethod
    def forward(ctx, init_canvas: torch.Tensor, lines: torch.Tensor, width: float, alpha: float, tau: float):
        assert init_canvas.is_cuda and init_canvas.dtype == torch.float32
        assert lines.is_cuda and lines.dtype == torch.float32
        init_canvas = init_canvas.contiguous()
        lines = lines.contiguous()
        H, W, C = init_canvas.shape
        assert C == 3 and lines.ndim == 2 and lines.shape[1] == 5
        N = lines.shape[0]
        if N == 0:
            ctx.N = 0
            return init_canvas.clone()

        out = torch.empty_like(init_canvas)
        need_grad = ctx.needs_input_grad[0] or ctx.needs_input_grad[1]
        num_chunks = (N + _CHUNK_SIZE - 1) // _CHUNK_SIZE
        ckpt_bytes = num_chunks * H * W * 3 * 4
        striped = bool(need_grad and ckpt_bytes > _MAX_CKPT_BYTES)

        ckpts = (
            torch.empty((num_chunks, H, W, 3), device=init_canvas.device, dtype=torch.float32)
            if (need_grad and not striped)
            else None
        )

        _, soft_fwd_k, _ = _get_kernels()
        grid = ((W + 15) // 16, (H + 15) // 16, 1)
        block = (16, 16, 1)
        with _ext_stream():
            soft_fwd_k(
                grid,
                block,
                (
                    _as_cp(init_canvas),
                    _as_cp(lines),
                    _as_cp(out),
                    _as_cp(ckpts) if ckpts is not None else np.uintp(0),
                    np.int32(H),
                    np.int32(W),
                    np.int32(N),
                    np.float32(width),
                    np.float32(alpha),
                    np.float32(tau),
                    np.int32(1 if (need_grad and not striped) else 0),
                    np.int32(0),
                    np.int32(H),
                ),
            )

        if striped:
            ctx.save_for_backward(init_canvas, lines)
        else:
            ctx.save_for_backward(lines, ckpts)
        ctx.params = (H, W, N, num_chunks, float(width), float(alpha), float(tau))
        ctx.N = N
        ctx.striped = striped
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.N == 0:
            return grad_out.clone(), None, None, None, None

        H, W, N, num_chunks, width, alpha, tau = ctx.params
        grad_out = grad_out.contiguous()
        grad_init = torch.empty((H, W, 3), device=grad_out.device, dtype=torch.float32)
        grad_lines = torch.zeros((N, 5), device=grad_out.device, dtype=torch.float32)
        _, soft_fwd_k, soft_bwd_k = _get_kernels()
        block = (16, 16, 1)

        if not ctx.striped:
            lines, ckpts = ctx.saved_tensors
            grid = ((W + 15) // 16, (H + 15) // 16, 1)
            with _ext_stream():
                soft_bwd_k(
                    grid,
                    block,
                    (
                        _as_cp(lines),
                        _as_cp(ckpts),
                        _as_cp(grad_out),
                        _as_cp(grad_init),
                        _as_cp(grad_lines),
                        np.int32(H),
                        np.int32(W),
                        np.int32(N),
                        np.int32(num_chunks),
                        np.float32(width),
                        np.float32(alpha),
                        np.float32(tau),
                        np.int32(0),
                        np.int32(H),
                    ),
                )
        else:
            init_canvas, lines = ctx.saved_tensors
            budget = min(_MAX_CKPT_BYTES // 2, 128 * 1024 * 1024)
            raw_sh = (budget // max(num_chunks * W * 12, 1)) // 16 * 16
            strip_h = min(H, max(16, raw_sh))
            strip_ckpts_flat = torch.empty(num_chunks * strip_h * W * 3, device=lines.device, dtype=torch.float32)
            strip_out_buf = torch.empty((strip_h, W, 3), device=lines.device, dtype=torch.float32)

            for y0 in range(0, H, strip_h):
                sh = min(strip_h, H - y0)
                grid = ((W + 15) // 16, (sh + 15) // 16, 1)
                ckpts_s = strip_ckpts_flat[: num_chunks * sh * W * 3].view(num_chunks, sh, W, 3)
                init_s = init_canvas[y0 : y0 + sh].contiguous()
                out_s = strip_out_buf[:sh]
                gout_s = grad_out[y0 : y0 + sh].contiguous()
                ginit_s = grad_init[y0 : y0 + sh]
                with _ext_stream():
                    soft_fwd_k(
                        grid,
                        block,
                        (
                            _as_cp(init_s),
                            _as_cp(lines),
                            _as_cp(out_s),
                            _as_cp(ckpts_s),
                            np.int32(sh),
                            np.int32(W),
                            np.int32(N),
                            np.float32(width),
                            np.float32(alpha),
                            np.float32(tau),
                            np.int32(1),
                            np.int32(y0),
                            np.int32(H),
                        ),
                    )
                    soft_bwd_k(
                        grid,
                        block,
                        (
                            _as_cp(lines),
                            _as_cp(ckpts_s),
                            _as_cp(gout_s),
                            _as_cp(ginit_s),
                            _as_cp(grad_lines),
                            np.int32(sh),
                            np.int32(W),
                            np.int32(N),
                            np.int32(num_chunks),
                            np.float32(width),
                            np.float32(alpha),
                            np.float32(tau),
                            np.int32(y0),
                            np.int32(H),
                        ),
                    )

        return (
            grad_init if ctx.needs_input_grad[0] else None,
            grad_lines if ctx.needs_input_grad[1] else None,
            None,
            None,
            None,
        )


def soft_render_lines(
    init_canvas: torch.Tensor,
    lines: torch.Tensor,
    width: float,
    alpha: float,
    tau: float,
) -> torch.Tensor:
    """Differentiable soft-distance-field line alpha compositing."""
    return SoftLineRenderFn.apply(init_canvas, lines, width, alpha, tau)


class HardColorRenderFn(Function):
    @staticmethod
    def forward(ctx, init_canvas: torch.Tensor, geom: torch.Tensor, rgb: torch.Tensor, width: float, alpha: float):
        assert init_canvas.is_cuda and init_canvas.dtype == torch.float32
        assert geom.is_cuda and geom.dtype == torch.float32
        assert rgb.is_cuda and rgb.dtype == torch.float32
        init_canvas = init_canvas.contiguous()
        geom = geom.contiguous()
        rgb = rgb.contiguous()
        H, W, C = init_canvas.shape
        N = geom.shape[0]
        assert C == 3 and geom.shape == (N, 2) and rgb.shape == (N, 3)
        if N == 0:
            ctx.N = 0
            return init_canvas.clone()

        lines = torch.cat([geom, rgb], dim=1).contiguous()
        canvas_bytes = H * W * 3 * 4
        striped = canvas_bytes > _MAX_HARD_COLOR_BYTES
        if not striped:
            out = hard_render_lines(init_canvas, lines, width=width, alpha=alpha)
            strip_h = H
        else:
            raw_sh = (max(_MAX_HARD_COLOR_BYTES // 2, 1) // max(W * 12, 1)) // 16 * 16
            strip_h = min(H, max(16, raw_sh))
            out = torch.empty_like(init_canvas)
            hard_k, _, _ = _get_kernels()
            block = (16, 16, 1)
            for y0 in range(0, H, strip_h):
                sh = min(strip_h, H - y0)
                grid = ((W + 15) // 16, (sh + 15) // 16, 1)
                init_s = init_canvas[y0 : y0 + sh].contiguous()
                out_s = out[y0 : y0 + sh]
                with _ext_stream():
                    hard_k(
                        grid,
                        block,
                        (
                            _as_cp(init_s),
                            _as_cp(lines),
                            _as_cp(out_s),
                            np.int32(sh),
                            np.int32(W),
                            np.int32(N),
                            np.float32(width),
                            np.float32(alpha),
                            np.int32(y0),
                            np.int32(H),
                        ),
                    )
        ctx.save_for_backward(geom)
        ctx.params = (H, W, N, (N + _CHUNK_SIZE - 1) // _CHUNK_SIZE, float(width), float(alpha))
        ctx.N = N
        ctx.striped = striped
        ctx.strip_h = strip_h
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.N == 0:
            return grad_out.clone(), None, None, None, None

        (geom,) = ctx.saved_tensors
        H, W, N, num_chunks, width, alpha = ctx.params
        grad_out = grad_out.contiguous()

        grad_init = torch.empty((H, W, 3), device=geom.device, dtype=torch.float32)
        grad_rgb = torch.zeros((N, 3), device=geom.device, dtype=torch.float32)

        hc_bwd_k, _, _ = _get_hard_extra_kernels()
        block = (16, 16, 1)
        if not ctx.striped:
            grid = ((W + 15) // 16, (H + 15) // 16, 1)
            with _ext_stream():
                hc_bwd_k(
                    grid,
                    block,
                    (
                        _as_cp(geom),
                        _as_cp(grad_out),
                        _as_cp(grad_init),
                        _as_cp(grad_rgb),
                        np.int32(H),
                        np.int32(W),
                        np.int32(N),
                        np.int32(num_chunks),
                        np.float32(width),
                        np.float32(alpha),
                        np.int32(0),
                        np.int32(H),
                    ),
                )
        else:
            strip_h = ctx.strip_h
            for y0 in range(0, H, strip_h):
                sh = min(strip_h, H - y0)
                grid = ((W + 15) // 16, (sh + 15) // 16, 1)
                gout_s = grad_out[y0 : y0 + sh].contiguous()
                ginit_s = grad_init[y0 : y0 + sh]
                with _ext_stream():
                    hc_bwd_k(
                        grid,
                        block,
                        (
                            _as_cp(geom),
                            _as_cp(gout_s),
                            _as_cp(ginit_s),
                            _as_cp(grad_rgb),
                            np.int32(sh),
                            np.int32(W),
                            np.int32(N),
                            np.int32(num_chunks),
                            np.float32(width),
                            np.float32(alpha),
                            np.int32(y0),
                            np.int32(H),
                        ),
                    )

        return (
            grad_init if ctx.needs_input_grad[0] else None,
            None,
            grad_rgb if ctx.needs_input_grad[2] else None,
            None,
            None,
        )


def hard_render_colors(
    init_canvas: torch.Tensor,
    geom: torch.Tensor,
    rgb: torch.Tensor,
    width: float,
    alpha: float,
) -> torch.Tensor:
    """Exact strict hard-cutoff rendering differentiable w.r.t. init_canvas and rgb (zero checkpoints)."""
    return HardColorRenderFn.apply(init_canvas, geom, rgb, width, alpha)


@torch.no_grad()
def compute_line_contributions(
    init_canvas: torch.Tensor,
    lines: torch.Tensor,
    weight_map: torch.Tensor,
    width: float,
    alpha: float,
) -> torch.Tensor:
    """Compute exact transmittance-weighted L1 contribution score for each line."""
    assert init_canvas.is_cuda and lines.is_cuda and weight_map.is_cuda
    init_canvas = init_canvas.contiguous()
    lines = lines.contiguous()
    weight_map = weight_map.contiguous()
    H, W, C = init_canvas.shape
    N = lines.shape[0]
    assert C == 3 and lines.shape == (N, 5) and weight_map.shape == (H, W)
    if N == 0:
        return torch.empty(0, device=lines.device, dtype=torch.float32)

    total_hits = torch.empty((H, W), device=lines.device, dtype=torch.int32)
    scores = torch.zeros(N, device=lines.device, dtype=torch.float32)
    _, count_k, score_k = _get_hard_extra_kernels()
    grid = ((W + 15) // 16, (H + 15) // 16, 1)
    block = (16, 16, 1)
    with _ext_stream():
        count_k(
            grid,
            block,
            (
                _as_cp(lines),
                _as_cp(total_hits),
                np.int32(H),
                np.int32(W),
                np.int32(N),
                np.float32(width),
            ),
        )
        score_k(
            grid,
            block,
            (
                _as_cp(init_canvas),
                _as_cp(lines),
                _as_cp(weight_map),
                _as_cp(total_hits),
                _as_cp(scores),
                np.int32(H),
                np.int32(W),
                np.int32(N),
                np.float32(width),
                np.float32(alpha),
            ),
        )
    return scores


@torch.no_grad()
def compute_line_exact_utilities(
    init_canvas: torch.Tensor,
    target: torch.Tensor,
    lines: torch.Tensor,
    weight_map: torch.Tensor,
    width: float,
    alpha: float,
) -> torch.Tensor:
    """Compute exact leave-one-out weighted SSE delta upon single-line deletion."""
    assert init_canvas.is_cuda and target.is_cuda and lines.is_cuda and weight_map.is_cuda
    init_canvas = init_canvas.contiguous()
    target = target.contiguous()
    lines = lines.contiguous()
    weight_map = weight_map.contiguous()
    H, W, C = init_canvas.shape
    N = lines.shape[0]
    assert C == 3 and target.shape == (H, W, 3) and lines.shape == (N, 5) and weight_map.shape == (H, W)
    if N == 0:
        return torch.empty(0, device=lines.device, dtype=torch.float32)

    final_canvas = hard_render_lines(init_canvas, lines, width=width, alpha=alpha)
    total_hits = torch.empty((H, W), device=lines.device, dtype=torch.int32)
    scores = torch.zeros(N, device=lines.device, dtype=torch.float32)
    _, count_k, _ = _get_hard_extra_kernels()
    util_k, _ = _get_phase6_kernels()
    grid = ((W + 15) // 16, (H + 15) // 16, 1)
    block = (16, 16, 1)
    with _ext_stream():
        count_k(
            grid,
            block,
            (
                _as_cp(lines),
                _as_cp(total_hits),
                np.int32(H),
                np.int32(W),
                np.int32(N),
                np.float32(width),
            ),
        )
        util_k(
            grid,
            block,
            (
                _as_cp(init_canvas),
                _as_cp(final_canvas),
                _as_cp(target),
                _as_cp(lines),
                _as_cp(weight_map),
                _as_cp(total_hits),
                _as_cp(scores),
                np.int32(H),
                np.int32(W),
                np.int32(N),
                np.float32(width),
                np.float32(alpha),
            ),
        )
    return scores


@torch.no_grad()
def compute_line_priority_stats(
    target: torch.Tensor,
    lines: torch.Tensor,
    weight_map: torch.Tensor,
    width: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-line (hit_count, sum_weight, sum_weighted_l1_err_vs_target)."""
    assert target.is_cuda and lines.is_cuda and weight_map.is_cuda
    target = target.contiguous()
    lines = lines.contiguous()
    weight_map = weight_map.contiguous()
    H, W, C = target.shape
    N = lines.shape[0]
    assert C == 3 and lines.shape == (N, 5) and weight_map.shape == (H, W)
    if N == 0:
        empty = torch.empty(0, device=lines.device, dtype=torch.float32)
        return empty, empty.clone(), empty.clone()

    out_cnt = torch.zeros(N, device=lines.device, dtype=torch.float32)
    out_w = torch.zeros(N, device=lines.device, dtype=torch.float32)
    out_w_err = torch.zeros(N, device=lines.device, dtype=torch.float32)
    _, prio_k = _get_phase6_kernels()
    grid = ((W + 15) // 16, (H + 15) // 16, 1)
    block = (16, 16, 1)
    with _ext_stream():
        prio_k(
            grid,
            block,
            (
                _as_cp(target),
                _as_cp(lines),
                _as_cp(weight_map),
                _as_cp(out_cnt),
                _as_cp(out_w),
                _as_cp(out_w_err),
                np.int32(H),
                np.int32(W),
                np.int32(N),
                np.float32(width),
            ),
        )
    return out_cnt, out_w, out_w_err


def _ref_render(init_canvas: torch.Tensor, lines: torch.Tensor, width: float, alpha: float, tau: float | None):
    H, W, _ = init_canvas.shape
    xs = (torch.arange(W, device=init_canvas.device, dtype=torch.float32) + 0.5) - 0.5 * W
    ys = (torch.arange(H, device=init_canvas.device, dtype=torch.float32) + 0.5) - 0.5 * H
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    canvas = init_canvas
    hw = 0.5 * width
    for i in range(lines.shape[0]):
        rho, th, r, g, b = lines[i]
        s = xx * torch.cos(th) + yy * torch.sin(th) - rho
        if tau is None:
            m = (torch.abs(s) <= hw).to(torch.float32)
        else:
            d = torch.sqrt(s * s + 1e-8)
            m = torch.sigmoid((hw - d) / tau)
        a = (alpha * m).unsqueeze(-1)
        rgb = torch.stack([r, g, b]).view(1, 1, 3)
        canvas = (1.0 - a) * canvas + a * rgb
    return canvas


def _run_self_tests():
    torch.manual_seed(42)
    device = torch.device("cuda")
    H, W = 48, 64

    # 1. Hard forward match
    init0 = torch.rand((H, W, 3), device=device, dtype=torch.float32)
    lines0 = torch.stack([
        (torch.rand(20, device=device) - 0.5) * 40.0,
        torch.rand(20, device=device) * math.pi,
        torch.rand(20, device=device),
        torch.rand(20, device=device),
        torch.rand(20, device=device),
    ], dim=1)
    out_hard = hard_render_lines(init0, lines0, width=1.6, alpha=0.08)
    ref_hard = _ref_render(init0, lines0, width=1.6, alpha=0.08, tau=None)
    hard_err = (out_hard - ref_hard).abs().max().item()
    print(f"[TEST] Hard forward max abs error (N=20): {hard_err:.2e}")
    assert hard_err < 1e-5, f"Hard forward mismatch: {hard_err}"

    # 2. Soft forward + backward match (N=20 and multi-chunk N=300, low & high alpha)
    for N, alpha in [(20, 0.08), (300, 0.08), (300, 0.8)]:
        init_ref = torch.rand((H, W, 3), device=device, dtype=torch.float32, requires_grad=True)
        lines_ref = torch.stack([
            (torch.rand(N, device=device) - 0.5) * 40.0,
            torch.rand(N, device=device) * math.pi,
            torch.rand(N, device=device),
            torch.rand(N, device=device),
            torch.rand(N, device=device),
        ], dim=1).detach().requires_grad_(True)

        init_cu = init_ref.detach().clone().requires_grad_(True)
        lines_cu = lines_ref.detach().clone().requires_grad_(True)

        target = torch.rand((H, W, 3), device=device, dtype=torch.float32)
        out_cu = soft_render_lines(init_cu, lines_cu, width=1.6, alpha=alpha, tau=0.8)
        out_ref = _ref_render(init_ref, lines_ref, width=1.6, alpha=alpha, tau=0.8)
        fwd_err = (out_cu - out_ref).abs().max().item()

        loss_cu = ((out_cu - target) ** 2).mean()
        loss_ref = ((out_ref - target) ** 2).mean()
        loss_cu.backward()
        loss_ref.backward()

        g_init_err = (init_cu.grad - init_ref.grad).abs().max().item()
        g_lines_err = (lines_cu.grad - lines_ref.grad).abs().max().item()
        cos_lines = torch.nn.functional.cosine_similarity(
            lines_cu.grad.flatten().unsqueeze(0),
            lines_ref.grad.flatten().unsqueeze(0),
        ).item()
        print(
            f"[TEST] Soft N={N:3d}, alpha={alpha:.2f}: fwd_err={fwd_err:.2e}, "
            f"g_init_err={g_init_err:.2e}, g_lines_err={g_lines_err:.2e}, cos={cos_lines:.7f}"
        )
        assert fwd_err < 1e-5
        assert g_init_err < 1e-4
        assert g_lines_err < 1e-4
        assert cos_lines > 0.99999

    # 3. Benchmark on (512, 350)
    BH, BW = 512, 350
    for N in [4000, 10000, 20000]:
        bg = torch.ones((BH, BW, 3), device=device, dtype=torch.float32)
        blines = torch.stack([
            (torch.rand(N, device=device) - 0.5) * 400.0,
            torch.rand(N, device=device) * math.pi,
            torch.rand(N, device=device),
            torch.rand(N, device=device),
            torch.rand(N, device=device),
        ], dim=1).requires_grad_(True)
        # Warmup
        o = soft_render_lines(bg, blines, 1.6, 0.08, 0.5)
        o.sum().backward()
        blines.grad.zero_()
        torch.cuda.synchronize()

        t0 = time.perf_counter()
        for _ in range(5):
            o = soft_render_lines(bg, blines, 1.6, 0.08, 0.5)
        torch.cuda.synchronize()
        fwd_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        t0 = time.perf_counter()
        for _ in range(5):
            o = soft_render_lines(bg, blines, 1.6, 0.08, 0.5)
            loss = o.mean()
            loss.backward()
            blines.grad.zero_()
        torch.cuda.synchronize()
        tot_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        t0 = time.perf_counter()
        for _ in range(5):
            _ = hard_render_lines(bg, blines.detach(), 1.6, 0.08)
        torch.cuda.synchronize()
        hard_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
        print(
            f"[BENCH 512x350] N={N:5d}: hard={hard_ms:.2f} ms, "
            f"soft_fwd={fwd_ms:.2f} ms, soft_fwd+bwd={tot_ms:.2f} ms"
        )

    # 4. Exact HardColor backward test
    for N, alpha in [(20, 0.08), (300, 0.08), (300, 0.8)]:
        init_ref = torch.rand((H, W, 3), device=device, dtype=torch.float32, requires_grad=True)
        geom = torch.stack([
            (torch.rand(N, device=device) - 0.5) * 40.0,
            torch.rand(N, device=device) * math.pi,
        ], dim=1)
        rgb_ref = torch.rand((N, 3), device=device, dtype=torch.float32, requires_grad=True)
        init_cu = init_ref.detach().clone().requires_grad_(True)
        rgb_cu = rgb_ref.detach().clone().requires_grad_(True)

        target = torch.rand((H, W, 3), device=device, dtype=torch.float32)
        out_cu = hard_render_colors(init_cu, geom, rgb_cu, width=1.6, alpha=alpha)
        out_ref = _ref_render(init_ref, torch.cat([geom, rgb_ref], dim=1), width=1.6, alpha=alpha, tau=None)
        ((out_cu - target) ** 2).mean().backward()
        ((out_ref - target) ** 2).mean().backward()

        g_init_err = (init_cu.grad - init_ref.grad).abs().max().item()
        g_rgb_err = (rgb_cu.grad - rgb_ref.grad).abs().max().item()
        cos_rgb = torch.nn.functional.cosine_similarity(
            rgb_cu.grad.flatten().unsqueeze(0),
            rgb_ref.grad.flatten().unsqueeze(0),
        ).item()
        print(
            f"[TEST] HardColor N={N:3d}, alpha={alpha:.2f}: "
            f"g_init_err={g_init_err:.2e}, g_rgb_err={g_rgb_err:.2e}, cos={cos_rgb:.7f}"
        )
        assert g_init_err < 1e-5
        assert g_rgb_err < 1e-5
        assert cos_rgb > 0.999999

    # 4b. Striped HardColor forward+backward test
    global _MAX_HARD_COLOR_BYTES
    N_hs = 300
    init_full_hc = torch.rand((H, W, 3), device=device, dtype=torch.float32, requires_grad=True)
    geom_hs = torch.stack([
        (torch.rand(N_hs, device=device) - 0.5) * 40.0,
        torch.rand(N_hs, device=device) * math.pi,
    ], dim=1)
    rgb_full_hc = torch.rand((N_hs, 3), device=device, dtype=torch.float32, requires_grad=True)
    target_hs = torch.rand((H, W, 3), device=device, dtype=torch.float32)

    out_full_hc = hard_render_colors(init_full_hc, geom_hs, rgb_full_hc, width=1.6, alpha=0.08)
    ((out_full_hc - target_hs) ** 2).mean().backward()

    init_strip_hc = init_full_hc.detach().clone().requires_grad_(True)
    rgb_strip_hc = rgb_full_hc.detach().clone().requires_grad_(True)
    old_hc_bytes = _MAX_HARD_COLOR_BYTES
    try:
        _MAX_HARD_COLOR_BYTES = 1024
        out_strip_hc = hard_render_colors(init_strip_hc, geom_hs, rgb_strip_hc, width=1.6, alpha=0.08)
        ((out_strip_hc - target_hs) ** 2).mean().backward()
    finally:
        _MAX_HARD_COLOR_BYTES = old_hc_bytes

    fwd_hs_err = (out_strip_hc - out_full_hc).abs().max().item()
    g_init_hs_err = (init_strip_hc.grad - init_full_hc.grad).abs().max().item()
    g_rgb_hs_err = (rgb_strip_hc.grad - rgb_full_hc.grad).abs().max().item()
    cos_rgb_hs = torch.nn.functional.cosine_similarity(
        rgb_strip_hc.grad.flatten().unsqueeze(0),
        rgb_full_hc.grad.flatten().unsqueeze(0),
    ).item()
    print(
        f"[TEST] HardColor striped (N={N_hs}): fwd_err={fwd_hs_err:.2e}, "
        f"g_init_err={g_init_hs_err:.2e}, g_rgb_err={g_rgb_hs_err:.2e}, cos={cos_rgb_hs:.7f}"
    )
    assert fwd_hs_err < 1e-6
    assert g_init_hs_err < 1e-5
    assert g_rgb_hs_err < 1e-5
    assert cos_rgb_hs > 0.999999

    # 5. Line contribution score test with non-uniform weight_map
    lines_c = torch.stack([
        (torch.rand(20, device=device) - 0.5) * 40.0,
        torch.rand(20, device=device) * math.pi,
        torch.rand(20, device=device),
        torch.rand(20, device=device),
        torch.rand(20, device=device),
    ], dim=1)
    wm_c = torch.rand((H, W), device=device, dtype=torch.float32) * 3.0 + 0.1
    scores_cu = compute_line_contributions(init0, lines_c, wm_c, width=1.6, alpha=0.08)

    # PyTorch reference for contributions
    xs = (torch.arange(W, device=device, dtype=torch.float32) + 0.5) - 0.5 * W
    ys = (torch.arange(H, device=device, dtype=torch.float32) + 0.5) - 0.5 * H
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    masks = [((xx * torch.cos(lines_c[i, 1]) + yy * torch.sin(lines_c[i, 1]) - lines_c[i, 0]).abs() <= 0.8) for i in range(20)]
    c_cur = init0.clone()
    scores_ref = torch.zeros(20, device=device, dtype=torch.float32)
    for i in range(20):
        m = masks[i]
        rem = torch.zeros((H, W), device=device, dtype=torch.int32)
        for j in range(i + 1, 20):
            rem += masks[j].to(torch.int32)
        T = (1.0 - 0.08) ** rem.float()
        rgb_i = lines_c[i, 2:5].view(1, 1, 3)
        delta_sum = (rgb_i - c_cur).abs().sum(dim=-1)
        scores_ref[i] = (wm_c * T * 0.08 * delta_sum * m.float()).sum()
        a = (0.08 * m.float()).unsqueeze(-1)
        c_cur = (1.0 - a) * c_cur + a * rgb_i
    contrib_err = (scores_cu - scores_ref).abs().max().item()
    print(f"[TEST] LineContribution max abs error (N=20): {contrib_err:.2e}")
    assert contrib_err < 1e-4

    # 5b. Exact leave-one-out deletion utility test
    tgt_u = torch.rand((H, W, 3), device=device, dtype=torch.float32)
    util_cu = compute_line_exact_utilities(init0, tgt_u, lines_c, wm_c, width=1.6, alpha=0.08)
    full_u = hard_render_lines(init0, lines_c, width=1.6, alpha=0.08)
    err_sq_full = ((full_u - tgt_u) ** 2)
    util_ref = torch.zeros(20, device=device, dtype=torch.float32)
    for i in range(20):
        keep = torch.cat([lines_c[:i], lines_c[i + 1 :]], dim=0)
        del_u = hard_render_lines(init0, keep, width=1.6, alpha=0.08)
        util_ref[i] = ((((del_u - tgt_u) ** 2) - err_sq_full) * wm_c.unsqueeze(-1)).sum()
    util_err = (util_cu - util_ref).abs().max().item()
    print(f"[TEST] LineExactUtility max abs error (N=20): {util_err:.2e}")
    assert util_err < 1e-4

    # 6. Benchmark HardColor fwd+bwd & LineContribution on (512, 350), N=20000
    bg = torch.ones((BH, BW, 3), device=device, dtype=torch.float32)
    bgeom = torch.stack([
        (torch.rand(20000, device=device) - 0.5) * 400.0,
        torch.rand(20000, device=device) * math.pi,
    ], dim=1)
    brgb = torch.rand((20000, 3), device=device, dtype=torch.float32, requires_grad=True)
    bwm = torch.ones((BH, BW), device=device, dtype=torch.float32)
    # Warmup
    ohc = hard_render_colors(bg, bgeom, brgb, 1.6, 0.04)
    ohc.mean().backward()
    brgb.grad.zero_()
    _ = compute_line_contributions(bg, torch.cat([bgeom, brgb.detach()], dim=1), bwm, 1.6, 0.04)
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(5):
        ohc = hard_render_colors(bg, bgeom, brgb, 1.6, 0.04)
        ohc.mean().backward()
        brgb.grad.zero_()
    torch.cuda.synchronize()
    hc_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    blines_full = torch.cat([bgeom, brgb.detach()], dim=1)
    t0 = time.perf_counter()
    for _ in range(5):
        _ = compute_line_contributions(bg, blines_full, bwm, 1.6, 0.04)
    torch.cuda.synchronize()
    ct_ms = (time.perf_counter() - t0) * 1000.0 / 5.0
    print(f"[BENCH 512x350] N=20000: hard_color_fwd+bwd={hc_ms:.2f} ms, line_contrib={ct_ms:.2f} ms")


if __name__ == "__main__":
    _run_self_tests()
