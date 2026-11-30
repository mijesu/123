import torch

print ("Hello World , 123")

print ("7890")

print ("ABCD")

print ("IJKL")


arr = [[i * 9 + j + 1 for j in range(9)] for i in range(9)]
for row in arr:
    print(" ".join(f"{n:2}" for n in row))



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
print(f"torch version: {torch.__version__}")
print(f"CUDA version: {torch.version.cuda}")
print(f"cuDNN version: {torch.backends.cudnn.version()}")
print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
print(f"cuDNN deterministic: {torch.backends.cudnn.deterministic}")
print(f"cuDNN benchmark: {torch.backends.cudnn.benchmark}")
print(f"cuDNN version: {torch.backends.cudnn.version()}")
print(f"cuDNN enabled: {torch.backends.cudnn.enabled}")
print(f"cuDNN deterministic: {torch.backends.cudnn.deterministic}")
