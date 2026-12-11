import torch
from PIL import Image
from torchvision import transforms
from pathlib import Path
from model import model

def predict_image(file): 
    img = Image.open(file).convert("RGB")
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        scores = model(x) # forward
        prob_dog = torch.sigmoid(scores).item() # вероятность класса 1 (собака) от 0.0 до 1.0
        
        if prob_dog >= 0.5:
            label = "dog"
            confidence = prob_dog * 100
        else:
            label = "cat"
            confidence = (1 - prob_dog) * 100
            
        print(f"Файл: {file.name} -> {label} (уверенность: {confidence:.2f}%)")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
model.load_state_dict(torch.load("./foundations/cnn/data/cnn_augmented_best_30.pt", weights_only=True))
model.eval() # switch to eval mode

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

folder = Path("./foundations/cnn/samples")
jpg_files = list(folder.glob("*.jp*g"))

if jpg_files:
    for image in jpg_files:
        predict_image(image)
else:
    raise FileNotFoundError("No image files found in the directory.")


