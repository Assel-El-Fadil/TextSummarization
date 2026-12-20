import torch

print("PyTorch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA version:", torch.version.cuda)
    print("GPU:", torch.cuda.get_device_name(0))
    print("GPU count:", torch.cuda.device_count())

    # Perform an actual GPU computation
    a = torch.rand(3000, 3000, device="cuda")
    b = torch.rand(3000, 3000, device="cuda")

    c = torch.matmul(a, b)

    print("Matrix multiplication:", c.shape)
    print("GPU computation successful!")
else:
    print("CUDA is not available!")
