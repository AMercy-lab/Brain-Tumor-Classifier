import cv2
from model_evaluation import evaluate_classifier
from gradcam_visualization import apply_gradcam
from model_training import train_classifier
from data_visualization import plot_class_distribution, plot_sample_images, visualize_gradcam_output
from data_preparation import load_and_split_data
import os
import torch
import torch.nn as nn
from torchvision import models, transforms
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings("ignore", category=UserWarning)


class BrainTumorDataset:
    """Custom dataset for brain tumor images."""

    def __init__(self, image_paths, labels, transform=None):
        valid_data = [(path, label) for path, label in zip(
            image_paths, labels) if cv2.imread(path) is not None]
        self.image_paths, self.labels = zip(
            *valid_data) if valid_data else ([], [])
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = cv2.imread(self.image_paths[index])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        label = self.labels[index]
        if self.transform:
            image = self.transform(image)
        return image, label


# Configuration
PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_DIR, "Brain Tumor Data Set")
METADATA_PATH = os.path.join(DATASET_DIR, "metadata.csv")
IMAGE_SIZE = (256, 256)
BATCH_SIZE = 32
NUM_EPOCHS = 10
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_SAVE_PATH = os.path.join(PROJECT_DIR, "model", "brain_tumor_model.pth")
FIGURES_DIR = os.path.join(PROJECT_DIR, "figures")

# Create directories
os.makedirs(FIGURES_DIR, exist_ok=True)
os.makedirs(os.path.join(PROJECT_DIR, "model"), exist_ok=True)

image_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


def main():
    """Main function to run the brain tumor classification pipeline."""
    # Load and split data
    data_splits = load_and_split_data(METADATA_PATH, DATASET_DIR)
    print(f"Training set: {len(data_splits['train']['image_paths'])} samples")
    print(
        f"Validation set: {len(data_splits['validation']['image_paths'])} samples")
    print(f"Test set: {len(data_splits['test']['image_paths'])} samples")

    # Visualize data
    plot_class_distribution(data_splits['train']['labels'], FIGURES_DIR)
    plot_sample_images(data_splits['train']['image_paths'],
                       data_splits['train']['labels'], FIGURES_DIR)

    # Train or load model
    if not os.path.exists(MODEL_SAVE_PATH):
        train_dataset = BrainTumorDataset(
            data_splits['train']['image_paths'], data_splits['train']['labels'], transform=image_transforms)
        val_dataset = BrainTumorDataset(
            data_splits['validation']['image_paths'], data_splits['validation']['labels'], transform=image_transforms)
        train_loader = DataLoader(
            train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(
            val_dataset, batch_size=BATCH_SIZE, num_workers=0)

        model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model = model.to(DEVICE)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
        model = train_classifier(
            model, train_loader, val_loader, criterion, optimizer, NUM_EPOCHS, DEVICE)
        torch.save(model.state_dict(), MODEL_SAVE_PATH)
    else:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load(MODEL_SAVE_PATH, map_location=DEVICE))
        model = model.to(DEVICE)

    # Optional Grad-CAM visualization
    target_layer = model.layer4[-1]
    sample_image_path = data_splits['test']['image_paths'][0]
    cam_visualization, predicted_class = apply_gradcam(
        model, sample_image_path, target_layer, DEVICE)
    visualize_gradcam_output(cam_visualization, predicted_class, FIGURES_DIR)

    # Evaluate model
    test_dataset = BrainTumorDataset(
        data_splits['test']['image_paths'], data_splits['test']['labels'], transform=image_transforms)
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, num_workers=0)
    evaluate_classifier(model, test_loader, DEVICE)
    print("Model evaluation completed.")


if __name__ == "__main__":
    main()
