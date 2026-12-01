import torch

a = torch.tensor(2.0, requires_grad=True)
b = torch.tensor(3.0, requires_grad=True)

c = a * b

with torch.no_grad():
    d = c * b

e = d * a

e.backward()

print(a.grad)           # 1
print(b.grad)           # 2

print(c.requires_grad)  # 3
print(d.requires_grad)  # 4
print(e.requires_grad)  # 5

print(d.grad_fn)        # 6