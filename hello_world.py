def get_device():
    """Return 'cuda' if a GPU is usable, otherwise 'cpu'."""
    try:
        import torch
    except ImportError:
        print("PyTorch not installed -> CPU mode")
        return "cpu"
    if torch.cuda.is_available():
        print(f"GPU mode: {torch.cuda.get_device_name(0)} (torch {torch.__version__}, CUDA {torch.version.cuda})")
        return "cuda"
    print(f"CPU mode (torch {torch.__version__} has no CUDA support)")
    return "cpu"

device = get_device()
print(f"Using device: {device}")


def _run_torch_op(device, op_name, op_fn, size=1024):
    """Create two random tensors on `device` and benchmark `op_fn(a, b)`."""
    try:
        import time
        import torch
    except ImportError:
        print(f"PyTorch not installed -> skipping {op_name}")
        return None

    a = torch.randn((size, size), device=device)
    b = torch.randn((size, size), device=device)

    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    c = op_fn(torch, a, b)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - start) * 1000

    print(f"{op_name} {size}x{size} on {c.device}: mean={c.mean().item():.4f}, time={elapsed_ms:.2f} ms")
    return c


def run_torch_matmul(device, size=1024):
    """Create two random tensors on `device` and run matrix multiplication."""
    return _run_torch_op(device, "Matmul", lambda torch, a, b: torch.matmul(a, b), size=size)


def run_torch_add(device, size=1024):
    """Create two random tensors on `device` and run element-wise addition."""
    return _run_torch_op(device, "Add", lambda torch, a, b: torch.add(a, b), size=size)


run_torch_matmul(device)
run_torch_add(device)

try:
    import torch
    print(f"torch version: {torch.__version__}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
    print(f"cuDNN deterministic: {torch.backends.cudnn.deterministic}")
    print(f"cuDNN benchmark: {torch.backends.cudnn.benchmark}")
except ImportError:
    print("PyTorch not installed -> skipping version info")

    print("Hello, World! This is a simple Python script that checks for GPU availability using PyTorch and performs basic tensor operations (matrix multiplication and addition) on the specified device (CPU or GPU). It also prints out relevant version information for PyTorch and CUDA/cuDNN if available." \
    "")

    print("If you have a compatible GPU and CUDA installed, the script will automatically use the GPU for computations. Otherwise, it will fall back to CPU mode.")
    print("You can modify the size of the tensors by changing the 'size' parameter in the 'run_torch_matmul' and 'run_torch_add' function calls.")

