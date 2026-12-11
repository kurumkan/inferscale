from model import model, train_loader, val_loader
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

best_model_path = "./foundations/cnn/data/augmented_30_adam_dropout.pt"
graph_path = "./foundations/cnn/data/augmented_30_adam_dropout.png"

learning_rate = 0.01
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# transfer model to gpu
model = model.to(device)

loss_fn = torch.nn.BCEWithLogitsLoss()

# first version - lower results
# optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
# second version higher accuracy
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

# История обучения для построения графиков
train_loss_history = []
train_acc_history = []
val_loss_history = []
val_acc_history = []

epochs = 30
best_val_acc = 0.0
for epoch in range(epochs):
    # обучение
    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for i, (images, labels) in enumerate(train_loader):
        # transfer train data to gpu
        images = images.to(device)
        labels = labels.to(device).float().unsqueeze(1)

        # forward
        scores = model(images) # forward
        loss = loss_fn(scores, labels)

        # optimization
        optimizer.zero_grad() # reset grads
        loss.backward() # backward pass
        optimizer.step() # update params with optimizer

        # Статистика для train
        train_loss += loss.item()
        predictions = (torch.sigmoid(scores) >= 0.5).float()
        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)

    avg_train_loss = train_loss / len(train_loader)
    train_acc = train_correct / train_total * 100

    # валидация
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device).float().unsqueeze(1)

            scores = model(images)
            loss = loss_fn(scores, labels)

            val_loss += loss.item()
            predictions = (torch.sigmoid(scores) >= 0.5).float()
            val_correct += (predictions == labels).sum().item()
            val_total += labels.size(0)

    avg_val_loss = val_loss / len(val_loader)
    val_acc = val_correct / val_total * 100

    # Сохраняем показатели текущей эпохи
    train_loss_history.append(avg_train_loss)
    train_acc_history.append(train_acc)
    val_loss_history.append(avg_val_loss)
    val_acc_history.append(val_acc)

    print(
        f"Epoch [{epoch + 1}/{epochs}] | "
        f"Train Loss: {avg_train_loss:.4f} | "
        f"Train Acc: {train_acc:.2f}% | "
        f"Val Loss: {avg_val_loss:.4f} | "
        f"Val Acc: {val_acc:.2f}%"
    )

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), best_model_path)

# Построение графиков
epoch_numbers = range(1, epochs + 1)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# График Accuracy
axes[0].plot(
    epoch_numbers,
    train_acc_history,
    marker="o",
    label="Train accuracy"
)

axes[0].plot(
    epoch_numbers,
    val_acc_history,
    marker="o",
    label="Validation accuracy"
)

axes[0].set_title("Model Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy (%)")
axes[0].set_xticks(list(epoch_numbers))
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# График Loss
axes[1].plot(
    epoch_numbers,
    train_loss_history,
    marker="o",
    label="Train loss"
)

axes[1].plot(
    epoch_numbers,
    val_loss_history,
    marker="o",
    label="Validation loss"
)

axes[1].set_title("Model Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].set_xticks(list(epoch_numbers))
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()

# Сохраняем графики в PNG
plt.savefig(
    graph_path,
    dpi=150
)
