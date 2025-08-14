import torch
from torchvision import transforms
from gradcam import GradCAM
from gradcam.utils import visualize_cam
from PIL import Image
import numpy as np


def visualize_gradcam(cam_map, image_tensor, device):
    """Generate Grad-CAM visualization for an image."""
    if isinstance(cam_map, np.ndarray):
        cam_map = torch.from_numpy(cam_map).float()
    cam_map = cam_map.squeeze()
    cam_map = (cam_map - cam_map.min()) / \
        (cam_map.max() - cam_map.min() + 1e-8)

    if isinstance(image_tensor, np.ndarray):
        image_tensor = torch.from_numpy(image_tensor).float()
    if image_tensor.shape[0] != 3:
        image_tensor = image_tensor.permute(2, 0, 1)

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(device)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(device)
    image_tensor = image_tensor * std + mean
    image_tensor = image_tensor.clamp(0, 1)

    _, result = visualize_cam(cam_map, image_tensor)
    return result


def apply_gradcam(model, image_path, target_layer, device, image_size=(256, 256)):
    """Apply Grad-CAM to visualize model attention."""
    model.eval()
    cam = GradCAM(model, target_layer)
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[
                             0.229, 0.224, 0.225])
    ])
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)

    output = model(image_tensor)
    predicted_class = output.argmax().item()

    cam_map = cam(image_tensor, class_idx=predicted_class)
    if isinstance(cam_map, tuple):
        cam_map = cam_map[0]

    vis_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor()
    ])
    vis_image_tensor = vis_transform(
        Image.open(image_path).convert('RGB')).to(device)
    cam_visualization = visualize_gradcam(cam_map, vis_image_tensor, device)
    return cam_visualization, predicted_class
