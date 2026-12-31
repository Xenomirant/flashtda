// Experimental endpoint loss and first-order student gradient. Each warp
// processes one row at a time. The two histograms store undirected edges
// once, so we mirror only the residual, not the numerator or denominator.
#include <cuda_runtime.h>
#include <math_constants.h>

namespace {
__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_down_sync(0xffffffffu, x, d);
    return x;
}

template<int N>
__global__ void assemble(const float* dist, const float* hist, const int* status,
                         float* sym, float* diag, float2* stats) {
    constexpr int warps = 8;
    __shared__ float parts[3][warps];
    __shared__ float radial;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const size_t batch = blockIdx.x, offset = size_t(gridDim.x) * N*N;
    const size_t base = batch * N*N;
    float num = 0, mass = 0, dot = 0;
    for (int i = warp; i < N; i += warps) {
        float row = 0;
        for (int j = lane; j < N; j += 32) {
            const size_t k = base + i*N + j, t = base + j*N + i;
            const float w = hist[k] + hist[k+offset];
            const float diff = dist[k+offset] - dist[k];
            const float r = w * diff;
            const float s = r + (hist[t]+hist[t+offset]) * (dist[t+offset]-dist[t]);
            sym[k] = s;
            row += s;
            mass += w;
            num += w * (diff * diff);
            dot += r * dist[k+offset];
        }
        row = warp_sum(row);
        if (!lane) diag[batch*N+i] = row;
    }
    num = warp_sum(num);
    mass = warp_sum(mass);
    dot = warp_sum(dot);
    if (!lane) {
        parts[0][warp] = num;
        parts[1][warp] = mass;
        parts[2][warp] = dot;
    }
    __syncthreads();
    if (!warp) {
        num = warp_sum(lane < warps ? parts[0][lane] : 0.f);
        mass = warp_sum(lane < warps ? parts[1][lane] : 0.f);
        dot = warp_sum(lane < warps ? parts[2][lane] : 0.f);
        if (!lane) {
            if (status[batch] || status[batch+gridDim.x]) num = mass = CUDART_NAN_F;
            stats[batch] = make_float2(num, mass);
            radial = 2.f * dot / N;
        }
    }
    __syncthreads();
    if (threadIdx.x < N) diag[batch*N+threadIdx.x] -= radial;
}

// Device-wide denominator. Do not synchronize with the host.
__global__ void reduce_loss(const float2* stats, int batches, float* value, float* mass) {
    float a = 0, b = 0;
    for (int i = threadIdx.x; i < batches; i += 32) {
        a += stats[i].x;
        b += stats[i].y;
    }
    a = warp_sum(a);
    b = warp_sum(b);
    if (!threadIdx.x) {
        *mass = b < 1.f ? 1.f : b;
        *value = a / *mass;
    }
}

__global__ void finish(const float* y, const float* diag, const float* scale,
                       const float* mass, const float* upstream, float* product,
                       int n, int width, size_t size) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < size) {
        size_t row = i / width;
        float v = diag[row] * y[i] - product[i];
        product[i] = ((4.f/scale[row/n]) * v / *mass) * *upstream;
    }
}
} // namespace

extern "C" int forward(cudaStream_t stream, int b, int n, const float* d, const float* h,
                       const int* status, float* sym, float* diag, float2* stats,
                       float* value, float* mass) {
    if (n == 64) assemble<64><<<b,256,0,stream>>>(d,h,status,sym,diag,stats);
    else if (n == 32) assemble<32><<<b,256,0,stream>>>(d,h,status,sym,diag,stats);
    else return cudaErrorInvalidValue;
    auto err = cudaGetLastError();
    if (err) return err;
    reduce_loss<<<1,32,0,stream>>>(stats,b,value,mass);
    return cudaGetLastError();
}

extern "C" int backward(cudaStream_t stream, int b, int n, int width, const float* y,
                        const float* diag, const float* scale, const float* mass,
                        const float* upstream, float* product) {
    size_t size = size_t(b)*n*width;
    finish<<<(size+255)/256,256,0,stream>>>(y,diag,scale,mass,upstream,product,n,width,size);
    return cudaGetLastError();
}
