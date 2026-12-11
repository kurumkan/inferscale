import torch
from model import model, test_loader

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
loss_fn = torch.nn.BCEWithLogitsLoss()
model.load_state_dict(torch.load("./foundations/cnn/data/cnn_augmented_best_30.pt", weights_only=True))

model.eval()
loss_acc = 0.0
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        scores = model(images)
        loss = loss_fn(scores, labels)

        loss_acc += loss.item()
        predictions = (torch.sigmoid(scores) >= 0.5).float()
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    avg_loss = loss_acc / len(test_loader)
    accuracy = correct / total * 100

    print(
        f"Avg loss: {avg_loss:.4f} | "
        f"Accuracy: {accuracy:.2f}%"
    )