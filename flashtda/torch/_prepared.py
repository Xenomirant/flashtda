"""Single-signature CUDA Graph replay for eager PyTorch endpoint losses."""
from math import isfinite
from threading import current_thread

import torch

from .._checks import require
from .._histogram import library_path, nvidia_backend, packaged


def _signature(x, y, projection):
    # Centering/Gram rounding can change edge ranks. Only replay the layout
    # and precision policy used at capture time.
    return (x.shape, y.shape, x.dtype, y.dtype, x.device, projection,
            torch.get_float32_matmul_precision(), torch.are_deterministic_algorithms_enabled(),
            current_thread(), torch.cuda.current_stream(x.device))


class _Plan:
    def __init__(self, fn, x, y, projection):
        self.signature = _signature(x, y, projection)
        self.x = x.detach().clone()
        self.y = y.detach().clone()
        self.graph = torch.cuda.CUDAGraph()

        def run():
            # Keep the unit-weight derivative in FP32 until the training
            # objective supplies its multiplier, just like the eager cast.
            student = self.y.float().requires_grad_()
            value = fn(self.x, student, kernel="cuda", projection=projection)
            return value.detach(), torch.autograd.grad(value, student)[0]

        stream = torch.cuda.Stream(device=x.device)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                run()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph, stream=stream):
            self.value, self.grad = run()


class _Replay(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, plan):
        plan.x.copy_(x)
        plan.y.copy_(y)
        plan.graph.replay()
        # A subsequent replay may precede backward or overwrite a loss
        # retained for logging. Neither result may alias the graph's buffers.
        if ctx.needs_input_grad[1]:
            ctx.save_for_backward(plan.grad.clone())
            ctx.dtype = y.dtype
        return plan.value.clone()

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, upstream):
        grad, = ctx.saved_tensors
        return None, (grad * upstream).to(ctx.dtype), None


class _EndpointLoss(torch.nn.Module):
    def __init__(self, *, cuda_graph: bool = False, projection: float = 0., execution=None):
        super().__init__()
        require(isinstance(cuda_graph, bool), "cuda_graph must be a boolean")
        if execution is not None:  # Compatibility with the first preview.
            require(execution in ("eager", "prepared"), "expected execution eager or prepared")
            require(not cuda_graph or execution == "prepared", "cuda_graph=True conflicts with execution='eager'")
            cuda_graph = execution == "prepared"
        require(isfinite(projection) and projection >= 0, "expected finite nonnegative projection")
        self.cuda_graph = cuda_graph
        self.projection = projection
        self._plan = None

    @property
    def has_graph(self) -> bool:
        """Whether a CUDA Graph is resident. Mismatched calls still run eagerly."""
        return self._plan is not None

    def clear_graph(self) -> None:
        """Release the graph and its buffers. The next eligible call can capture again."""
        self._plan = None

    def __getstate__(self):
        # A graph owns device pointers and must never be restored from a checkpoint.
        return dict(super().__getstate__(), _plan=None)

    def _eligible(self, x, y):
        types = (torch.float16, torch.bfloat16, torch.float32)
        return (x.is_cuda and nvidia_backend(torch) and x.device == y.device and x.ndim == y.ndim == 3
                and x.shape[:2] == y.shape[:2] and x.shape[1] == 64//self._dim
                and x.numel() and y.numel() and x.dtype in types and y.dtype in types
                and x.is_contiguous() and y.is_contiguous()
                and torch.cuda.current_device() == x.device.index
                and not torch.cuda.is_current_stream_capturing())

    def _available(self, device):
        return nvidia_backend(torch) and (packaged(device, self._dim) or library_path(dim=self._dim).is_file())

    def capture(self, x, y):
        """Capture for these example inputs and return self. Call before training.

        Requires cuda_graph=True, contiguous CUDA features on the current
        device and an installed accelerator. Capture synchronizes the device.
        """
        require(self.cuda_graph, "use cuda_graph=True to capture")
        require(self._eligible(x, y),
                f"expected aligned contiguous FP16/BF16/FP32 clouds of {64//self._dim} points "
                "on the current CUDA device outside graph capture")
        require(self._available(x.device), "install the CUDA kernels before capturing the loss")
        with torch.inference_mode(False), torch.enable_grad():
            self._plan = _Plan(self._fn, x, y, self.projection)
        return self

    # Earlier preview scripts can keep using the original method names.
    prepare = capture
    is_prepared = has_graph
    clear = clear_graph

    def forward(self, x, y):
        if (self.cuda_graph and not torch.compiler.is_compiling()
                and self._eligible(x, y)):
            plan = self._plan
            if (plan is None and torch.is_grad_enabled() and y.requires_grad
                    and self._available(x.device)):
                self.capture(x, y)
                plan = self._plan
            if plan is not None and plan.signature == _signature(x, y, self.projection):
                return _Replay.apply(x.detach(), y, plan)
        return self._fn(x, y, projection=self.projection)
