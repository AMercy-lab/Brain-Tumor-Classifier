import os
import cv2
import random
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def plot_class_distribution(labels, figures_dir, class_names=['Healthy', 'Tumor']):
    """Plot the distribution of classes in the dataset."""
    unique_labels, counts = np.unique(labels, return_counts=True)
    plt.bar(class_names, counts)
    plt.title('Class Distribution')
    plt.xlabel('Class')
    plt.ylabel('Number of Samples')
    plt.savefig(os.path.join(figures_dir, 'class_distribution.png'))
    plt.close()


def plot_sample_images(image_paths, labels, figures_dir, num_samples=4, class_names=['Healthy', 'Tumor']):
    """Plot sample images from each class."""
    healthy_indices = [i for i, label in enumerate(labels) if label == 0]
    tumor_indices = [i for i, label in enumerate(labels) if label == 1]
    selected_healthy = random.sample(
        healthy_indices, min(num_samples, len(healthy_indices)))
    selected_tumor = random.sample(
        tumor_indices, min(num_samples, len(tumor_indices)))

    fig, axes = plt.subplots(2, num_samples, figsize=(15, 5))
    for i, idx in enumerate(selected_healthy):
        img = cv2.imread(image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[0, i].imshow(img)
        axes[0, i].set_title(class_names[0])
        axes[0, i].axis('off')
    for i, idx in enumerate(selected_tumor):
        img = cv2.imread(image_paths[idx])
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        axes[1, i].imshow(img)
        axes[1, i].set_title(class_names[1])
        axes[1, i].axis('off')
    plt.suptitle('Sample Images')
    plt.savefig(os.path.join(figures_dir, 'sample_images.png'))
    plt.close()


def visualize_gradcam_output(cam_visualization, predicted_class, figures_dir, image_size=(256, 256)):
    """Save Grad-CAM visualization."""
    plt.imshow(cam_visualization.permute(1, 2, 0).cpu().numpy())
    plt.title(f'Predicted: {"Tumor" if predicted_class == 1 else "Healthy"}')
    plt.savefig(os.path.join(figures_dir, 'gradcam_visualization.png'))
    plt.close()
