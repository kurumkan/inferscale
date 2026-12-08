from torchvision.datasets import OxfordIIITPet
import torch
from torchvision import transforms
from torch.utils.data import DataLoader

# Chain Resize + ToTensor using Compose
transform = transforms.Compose([
    transforms.Resize((128, 128)),      
    transforms.ToTensor()            
])

# transform images into float tensors
train_data = OxfordIIITPet(
    root="data",
    split="trainval",                 # Replaces train=True
    target_types="binary-category",   # 0 = Cat, 1 = Dog
    download=True,
    transform=transform
)

loader = DataLoader(train_data, batch_size=64, shuffle=True)

# Flatten the (3, 128, 128) image into 2352 features before Linear
model = torch.nn.Sequential(
    torch.nn.Flatten(),               # Converts (64, 3, 128, 128) -> (64, 2352)
    torch.nn.Linear(128 * 128 * 3, 128),# 2352 inputs for RGB (use 784 if Grayscale)
    torch.nn.ReLU(),
    torch.nn.Linear(128, 1)
)

loss_fn = torch.nn.BCEWithLogitsLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(10):
    for images, target in loader:       
        scores = model(images) # forward
        logits = model(images).squeeze(1)  # (B, 1) → (B,)
        loss = loss_fn(logits, target.float())

        optimizer.zero_grad() # reset grads
        loss.backward() # backward pass
        optimizer.step() # update params with optimizer

test_data = OxfordIIITPet(
    root="data",
    split="test",
    target_types="binary-category",
    download=True,
    transform=transform
)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)    
# switch to eval mode
model.eval()

with torch.no_grad():
    total = 0
    correct = 0
    for images, target in test_loader:
        scores = model(images)
        
        logits = model(images).squeeze(1)
        predictions = (logits >= 0).long()  # 1 — собака, 0 — кошка
        correct += (predictions == target).sum().item()
        total += target.shape[0]

    print("Accuracy:", 100 * correct / total)


# save weights
torch.save(model.state_dict(), "./foundations/OxfordIIITPet/weights.pt")
