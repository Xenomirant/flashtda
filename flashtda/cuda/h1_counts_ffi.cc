#include <cuda_runtime_api.h>
#include <xla/ffi/api/ffi.h>
namespace ffi = xla::ffi;
extern "C" int h1_counts_v2(cudaStream_t, const float*, float*, int*, unsigned long long*, int, long long, int);

static ffi::Error Counts(cudaStream_t stream, ffi::BufferR3<ffi::F32> d,
                         ffi::ResultBufferR3<ffi::F32> out, ffi::ResultBufferR1<ffi::S32> status,
                         ffi::ResultBufferR2<ffi::S32> scratch, int32_t components) {
    const auto shape = d.dimensions();
    if (shape[0] <= 0 || shape[0] > INT32_MAX || shape[1] != 64 || shape[2] != 64 ||
        out->element_count() != d.element_count() || status->element_count() != shape[0] ||
        scratch->dimensions()[1] != 2)
        return ffi::Error::InvalidArgument("expected (B,64,64) distances and matching outputs");
    int err = h1_counts_v2(stream, d.typed_data(), out->typed_data(), status->typed_data(),
                            reinterpret_cast<unsigned long long*>(scratch->typed_data()),
                            shape[0], scratch->dimensions()[0], components);
    if (err) return ffi::Error::Internal(cudaGetErrorString(cudaError_t(err)));
    return ffi::Error::Success();
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(h1_counts_ffi, Counts,
    ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Arg<ffi::BufferR3<ffi::F32>>()
    .Ret<ffi::BufferR3<ffi::F32>>().Ret<ffi::BufferR1<ffi::S32>>()
    .Ret<ffi::BufferR2<ffi::S32>>().Attr<int32_t>("components"));
