'''
The compiled CUDA kernels of `_compiled`, loaded from fatbins built ahead of time and launched through the CUDA driver
API (ctypes on libcuda; no compiler, no CuPy). A fatbin holds machine code for the architectures in
`scripts/build_kernels.py` and PTX for compatible newer drivers. The GPU, driver and PyTorch build must
support the selected target. `scripts/build_kernels.py` builds the fatbins of
`_compiled.MODULES` into `kernels/` with a manifest of the hashes of their sources; a fatbin whose source has changed
since is refused. Loading one: about 2 ms (with the driver's cache of the PTX of a GPU newer than the machine code,
200 ms once per machine for that PTX).
'''
import ctypes
import hashlib
import json
import os

import torch

KERNELS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")

_cuda = None                                                       # libcuda, once loaded; False when there is none
_modules = {}                                                      # (module, device index) -> CUmodule
_functions = {}                                                    # (module, function, device index) -> CUfunction
_resident = {}                                                     # (module, function, device index, block) -> blocks at once
_COOPERATIVE_LAUNCH = 95                                           # CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH


def i64(x):
    '''A 64-bit integer argument of a kernel (long long).'''
    return ctypes.c_longlong(x)


def i32(x):
    '''A 32-bit integer argument of a kernel (int).'''
    return ctypes.c_int(x)


def u64(x):
    '''A 64-bit unsigned argument of a kernel (unsigned long long).'''
    return ctypes.c_ulonglong(x)


def digest(source: str, options) -> str:
    '''The hash under which the fatbin of a source with these compiler options is recorded.'''
    return hashlib.sha256((source + "\0" + " ".join(options)).encode()).hexdigest()


def _library():
    global _cuda
    if _cuda is None:
        try:
            _cuda = ctypes.WinDLL("nvcuda.dll") if os.name == "nt" else ctypes.CDLL("libcuda.so.1")
        except OSError:
            _cuda = False
    return _cuda


def loadable() -> bool:
    '''Whether the driver is there and the fatbins are built (a clone before `scripts/build_kernels.py`: no).'''
    return bool(_library()) and os.path.exists(os.path.join(KERNELS, "manifest.json"))


def _check(result: int, what: str):
    if result:
        name = ctypes.c_char_p()
        _cuda.cuGetErrorName(result, ctypes.byref(name))
        raise RuntimeError(f"{what}: {name.value.decode() if name.value else result}")


class Function:
    '''A kernel; called as CuPy's were: f(grid, block, args), on PyTorch's current stream of the device of its tensors.'''

    def __init__(self, module: str, name: str):
        self.module, self.name = module, name

    def __call__(self, grid, block, args, cooperative: bool = False):
        '''`cooperative`: all blocks resident at once (cuLaunchCooperativeKernel), for a kernel that waits on the whole
        grid; the grid at most `resident(block, device)` blocks.'''
        values, dev = [], None
        for a in args:
            if isinstance(a, torch.Tensor):
                if not a.is_contiguous():
                    raise ValueError(f"{self.name}: a kernel reads its tensors as contiguous")
                dev = a.device if dev is None else dev
                values.append(ctypes.c_void_p(a.data_ptr()))
            elif isinstance(a, ctypes._SimpleCData):
                values.append(a)
            else:                                                  # a bare Python number has no C type: say which
                raise TypeError(f"{self.name}: argument {a!r} needs a C type (i32, i64, u64)")
        if 0 in tuple(grid):                                       # no blocks: nothing to do (the driver refuses an empty grid;
            return                                                 # CuPy launched nothing; found by an H2 with no relation left)
        params = (ctypes.c_void_p * len(values))(*[ctypes.addressof(v) for v in values])   # values stay alive until the launch
        g = tuple(grid) + (1,) * (3 - len(grid))
        b = tuple(block) + (1,) * (3 - len(block))
        # The host cost of a launch is on the path of the step loops (the cubical walk launches 460 times on a smooth 64^3
        # volume): the device switched only when it is not current, the stream read as PyTorch's compiled kernels read it
        # (Inductor, Triton): 13.8 -> ~4 us a launch, against 3.4 us for cuLaunchKernel alone.
        if torch.cuda.current_device() == dev.index:
            self._launch(g, b, params, dev.index, cooperative)
        else:
            with torch.cuda.device(dev):                           # the primary context of that GPU current
                self._launch(g, b, params, dev.index, cooperative)

    def _launch(self, g, b, params, device, cooperative=False):
        f = _function(self.module, self.name, device)
        stream = ctypes.c_void_p(torch._C._cuda_getCurrentRawStream(device))
        if cooperative:
            _check(_cuda.cuLaunchCooperativeKernel(f, *g, *b, 0, stream, params), self.name)
        else:
            _check(_cuda.cuLaunchKernel(f, *g, *b, 0, stream, params, None), self.name)

    def resident(self, block: int, device: torch.device) -> int:
        '''The blocks of `block` threads that can be resident on the GPU at once (the grid of a cooperative launch); 0
        when the GPU cannot launch cooperatively.'''
        key = (self.module, self.name, device.index, block)
        if key not in _resident:
            with torch.cuda.device(device):
                f = _function(self.module, self.name, device.index)          # (loads the driver library)
                handle, able, per = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
                _check(_cuda.cuDeviceGet(ctypes.byref(handle), device.index), "cuDeviceGet")
                _check(_cuda.cuDeviceGetAttribute(ctypes.byref(able), _COOPERATIVE_LAUNCH, handle), "cuDeviceGetAttribute")
                _check(_cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(per), f, block, ctypes.c_size_t(0)), self.name)
                sms = torch.cuda.get_device_properties(device).multi_processor_count
                _resident[key] = per.value * sms if able.value else 0
        return _resident[key]


def _function(module: str, name: str, device: int):
    key = (module, name, device)
    if key not in _functions:
        if not _library():
            raise RuntimeError("the compiled kernels need the NVIDIA CUDA driver")
        if (module, device) not in _modules:
            with open(os.path.join(KERNELS, "manifest.json")) as f:
                built = json.load(f)
            from ._compiled import MODULES                         # the sources, to refuse a stale fatbin
            source, options = MODULES[module]
            if built.get(module) != digest(source, options):
                raise RuntimeError(f"kernels/{module}.fatbin was built from another source: run scripts/build_kernels.py")
            with open(os.path.join(KERNELS, module + ".fatbin"), "rb") as f:
                image = f.read()
            handle = ctypes.c_void_p()
            _check(_cuda.cuModuleLoadData(ctypes.byref(handle), image), f"loading kernels/{module}.fatbin")
            _modules[(module, device)] = handle
        f = ctypes.c_void_p()
        _check(_cuda.cuModuleGetFunction(ctypes.byref(f), _modules[(module, device)], name.encode()), f"{module}.{name}")
        _functions[key] = f
    return _functions[key]
