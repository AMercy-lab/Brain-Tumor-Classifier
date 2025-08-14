import torch


def train_classifier(model, train_loader, val_loader, criterion, optimizer, num_epochs, device):
    """Train the ResNet-18 model for brain tumor classification."""
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        print(
            f'Epoch {epoch+1}/{num_epochs}, Training Loss: {epoch_loss / len(train_loader):.4f}')

        model.eval()
        val_loss = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(
            f'Validation Loss: {val_loss / len(val_loader):.4f}, Accuracy: {correct / total:.4f}')
    return model
