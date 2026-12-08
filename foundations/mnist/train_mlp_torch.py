from torchvision.datasets import MNIST
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import ToTensor

# transform images into float tensors
# scale pixels down to [0, 1] range
train_data = MNIST(root="data", train=True, download=True, transform=ToTensor())

loader = DataLoader(train_data, batch_size=64, shuffle=True) # form batches & shuffle

model = torch.nn.Sequential(
        torch.nn.Linear(784, 128), # 784 входа, 128 нодов(выходов)
        torch.nn.ReLU(), # без изменений размерности
        torch.nn.Linear(128, 10) # 128 входов с предыдущего слоя, 10 нодов(выходов)
    )
loss_fn = torch.nn.CrossEntropyLoss() # getting loss
optimizer = torch.optim.SGD(model.parameters(), lr=0.01) # get optimizer to update grads with the learning rate

for epoch in range(10):
    for images, target in loader:
        x = images.reshape(-1, 784) # -1 тогда пайторч сам подстроит размерность под текущее количество картинок в батче    
        
        scores = model(x) # forward
        loss = loss_fn(scores, target)

        optimizer.zero_grad() # reset grads
        loss.backward() # backward pass
        optimizer.step() # update params with optimizer

# get 10_000 test pics
test_data = MNIST(root="data", train=False, download=True, transform=ToTensor())
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)    
# switch to eval mode
model.eval()

with torch.no_grad():
    total = 0
    correct = 0
    for images, target in test_loader:
        x = images.reshape(-1, 784)
        scores = model(x)
        
        # Get the index of the highest score (predicted digit 0-9) for each image
        predictions = scores.argmax(dim=1)
        
        # Compare predictions with true labels and sum the matches
        correct += (predictions == target).sum().item()
        total += target.shape[0]

    final_precision = 100 * correct / total     
    print("precision", final_precision)

# save weights
torch.save(model.state_dict(), "./foundations/mnist/mnist_weights.pt")

# get weights information
weights = torch.load("./foundations/mnist/mnist_weights.pt", weights_only=True)



print("Accuracy:", 100 * correct / total)
print("Always dog baseline:", 100 * dogs / total)
print("Cat recall:", 100 * cats_correct / (total - dogs))
print("Dog recall:", 100 * (correct - cats_correct) / dogs)

