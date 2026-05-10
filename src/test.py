import torch
x = torch.randn(3, 3, device="mps")
print(x.device)
y = x @ x  # any op forces real GPU work
print(y.device)