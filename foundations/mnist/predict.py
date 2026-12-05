import torch
from PIL import Image
from torchvision.transforms import ToTensor
from pathlib import Path

model = torch.nn.Sequential(
        torch.nn.Linear(784, 128), # 784 входа, 128 нодов(выходов)
        torch.nn.ReLU(), # без изменений размерности
        torch.nn.Linear(128, 10) # 128 входов с предыдущего слоя, 10 нодов(выходов)
    )
model.load_state_dict(torch.load("./foundations/mnist/mnist_weights.pt", weights_only=True))
# не особо нужен сейчас - скорее стандартно. Понадобится если добавить dropout
model.eval() # switch to eval mode

folder = Path("./foundations/mnist/input")
png_files = list(folder.glob("*.png"))
if png_files:
    img = Image.open(png_files[0]).convert("L")
else:
    raise FileNotFoundError("No .png files found in the directory.")

x = ToTensor()(img).reshape(1, 784)

with torch.no_grad():
    scores = model(x) # forward
    prediction = scores.argmax(dim=1)
    print(prediction.item())
