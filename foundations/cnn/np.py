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


