import numpy as np

def conv2d(x_input, k, b=0, padding=0, stride=1):
    result = []
    
    x = np.pad(x_input, pad_width=padding)

    result_row = 0
    for i in range(0, len(x) - len(k) + 1, stride):
        result.append([])
        for j in range(0, len(x[0]) - len(k[0]) + 1, stride):
            item = (x[i:i + len(k), j:j + len(k[0])] * k).sum() + b
            result[result_row].append(item)
        result_row += 1
        
    return np.array(result)

def conv2d_multi_in(x, k, b=0, padding=0, stride=1):
    _, H, W = x.shape
    _, k_h, k_w = k.shape
    h_out = (H + 2 * padding - k_h) // stride + 1
    w_out = (W + 2 * padding - k_w) // stride + 1
    acc = np.zeros((h_out, w_out))
    for i in range(len(x)):
        acc += conv2d(x[i], k[i], 0, padding, stride)       
            
    return acc + b

def conv2d_multi_in_out(x, weights, bias, padding=0, stride=1):
    acc = []
    for i in range(len(weights)):
        result = conv2d_multi_in(x, weights[i], bias[i], padding, stride)
        acc.append(result)

    return np.array(acc)

x = np.array([
    [1, 2, 3, 0],
    [4, 5, 6, 1],
    [7, 8, 9, 2],
    [0, 1, 2, 3]
])
k = np.array([
    [1,  0],
    [0, -1]
])
result = conv2d(x, k, 1, 1, 2)
print(result)


x = np.array([
    [
        [1, 2, 3],
        [4, 5, 6],
        [7, 8, 9]
    ],
    [
        [2, 0, 1],
        [3, 4, 0],
        [1, 2, 5]
    ]
])
k = np.array([
    [
        [1,  0],
        [0, -1]
    ],
    [
        [0, 1],
        [1, 0]
    ]
])
result = conv2d_multi_in(x, k, b=1, padding=1, stride=2)
print(result)

weights = np.array([
    [
        [[1, 0],
         [0, -1]],

        [[0, 1],
         [1, 0]]
    ],
    [
        [[1, 1],
         [0, 0]],

        [[-1, 0],
         [0, 0]]
    ]
])

bias = np.array([1, -1])

result = conv2d_multi_in_out(x, weights, bias, padding=0, stride=1)
print(result)