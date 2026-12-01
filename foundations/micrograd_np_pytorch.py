import numpy as np
import torch
from micrograd import *

# comparing forward and back propagation implementation with micrograd, numpy and pytorch

# helper for - get relu for numpy object
def relu(X):
    return np.maximum(0, X)

X = np.array([
    [1.0, 2.0],
    [-2.0, 1.0],
    [3.0, -1.0]
])

Y = np.array([
    [1.0],
    [-1.0],
    [2.0]
])

W1 = np.array([
    [1.0, -2.0, 0.5],
    [-1.0, 1.0, 2.0]
])

b1 = np.array([0.5, -0.5, 1.0])

W2 = np.array([
    [2.0],
    [-1.0],
    [0.5]
])

b2 = np.array([0.25])

z1 = X @ W1 + b1
h = relu(z1)
pred = h @ W2 + b2
loss = np.sum((pred - Y) ** 2)

d_pred = 2 * (pred - Y)
dw2 = h.T @ d_pred
db2 = np.sum(d_pred, axis=0) 
dh = d_pred @ W2.T
dz1 = dh * (z1 > 0)
dw1 = X.T @ dz1
db1 = np.sum(dz1, axis=0)
dx = dz1 @ W1.T


x_p = torch.tensor(X, requires_grad=True)
y_p = torch.tensor(Y)
w1_p = torch.tensor(W1, requires_grad=True)
w2_p = torch.tensor(W2, requires_grad=True)
b1_p = torch.tensor(b1, requires_grad=True)
b2_p = torch.tensor(b2, requires_grad=True)

z1_p = x_p @ w1_p + b1_p
h_p = torch.relu(z1_p)
pred_p = h_p @ w2_p + b2_p
loss_p = torch.sum((pred_p - y_p) ** 2)
loss_p.backward()

np.testing.assert_allclose(
    pred,
    pred_p.detach().cpu().numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    loss,
    loss_p.detach().cpu().numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    dw1,
    w1_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    dw2,
    w2_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    db1,
    b1_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    db2,
    b2_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    dx,
    x_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)

## with micrograd
x_m = [
    [Value(1.0), Value(2.0)],
    [Value(-2.0), Value(1.0)],
    [Value(3.0), Value(-1.0)]
]
w1_m = [
    [Value(1.0), Value(-2.0), Value(0.5)],
    [Value(-1.0), Value(1.0), Value(2.0)]
]
b1_m = [Value(0.5), Value(-0.5), Value(1.0)]
y_m = [
    [Value(1.0)],
    [Value(-1.0)],
    [Value(2.0)]
]
w2_m = [
    [Value(2.0)],
    [Value(-1.0)],
    [Value(0.5)]
]
b2_m = [Value(0.25)]

z1_m = add_bias(matmul(x_m, w1_m), b1_m)
h_m = relu_matrix(z1_m)
pred_m = add_bias(matmul(h_m, w2_m), b2_m)

# find loss
loss_m = Value(0.0)

for i in range(len(pred_m)):
    for j in range(len(pred_m[0])):
        loss_m += (pred_m[i][j] - y_m[i][j]) ** 2

loss_m.backward()

np.testing.assert_allclose(
    np.array([[item.data for item in row ] for row in pred_m]),
    pred_p.detach().cpu().numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    np.array(loss_m.data),
    loss_p.detach().cpu().numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    np.array([[item.grad for item in row ] for row in w1_m]),
    w1_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    np.array([[item.grad for item in row ] for row in w2_m]),
    w2_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    np.array([item.grad for item in b1_m]),
    b1_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    np.array([item.grad for item in b2_m]),
    b2_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)
np.testing.assert_allclose(
    np.array([[item.grad for item in row ] for row in x_m]),
    x_p.grad.numpy(),
    atol=1e-8,
    rtol=0
)

print("All comparisons passed")