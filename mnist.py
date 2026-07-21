import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

#data preprecessing 
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])

#load mnıst dataset 
train_dataset=torchvision.datasets.MNIST(
    root='./data', train=True, download=True, transform=transform)
test_dataset=torchvision.datasets.MNIST(
    root='./data', train=False, download=True, transform=transform)

#create data loaders
train_loader=DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader=DataLoader(dataset=test_dataset, batch_size=1000, shuffle=False)

#create the neural network
class MNISTModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten=nn.Flatten()
        self.layers=nn.Sequential(
            nn.Linear(784,128),
            nn.ReLU(),
            nn.Linear(128,10)
        )
    def forward(self,x):
        x=self.flatten(x)
        x=self.layers(x)
        return x 

#check if GPU is available
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

#initialize the model and move it to the device
model=MNISTModel().to(device)

#loss function and optimizer
loss_function=nn.CrossEntropyLoss()
optimizer=optim.Adam(model.parameters(), lr=0.001)


def train_epoch(model, device, train_loader, optimizer, loss_function):
    model.train()
    running_loss=0.0
    correct=0
    total=0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)

        optimizer.zero_grad()
        output=model(data)
        loss=loss_function(output, target)
        loss.backward()
        optimizer.step()
        
        #tracking loss and accuracy
        running_loss+=loss.item()
        _, predicted=output.max(1)
        total+=target.size(0)
        correct+=predicted.eq(target).sum().item()

        #print every 100 batches
        if batch_idx % 100 == 0:
            avg_loss=running_loss/100
            accuracy=100.*correct/total
            print(f'[{batch_idx * 64}/60000] '
                  f'Loss: {avg_loss:.3f} | Accuracy: {accuracy:.1f}%')
            running_loss=0.0

#evaluation
def evaluation(model,test_loader,device):
    model.eval()
    correct=0
    total=0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs=model(inputs)
            _, predicted=outputs.max(1)
            total+=targets.size(0)
            correct+=predicted.eq(targets).sum().item()

    accuracy=100.*correct/total
    return accuracy

#training loop
num_epochs=10
for epoch in range(num_epochs):
    print(f'\nEpoch: {epoch+1}')
    train_epoch(model, device, train_loader, optimizer, loss_function)
    accuracy=evaluation(model, test_loader, device)
    print(f'Test Accuracy: {accuracy:.2f}%')
