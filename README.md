# Brain Tumor Classification with Deep Learning

## Project Overview

This project develops a deep learning model to classify brain MRI images as either "Healthy" or "Tumor" using a pre-trained ResNet-18 model fine-tuned on a brain tumor dataset. The pipeline includes data preprocessing, model training, evaluation, and optional visualization using Grad-CAM to interpret model predictions. The goal is to achieve high classification accuracy while exploring model interpretability, which is critical for medical applications.

## Motivation

Brain tumors are a significant health concern, and early detection via medical imaging is crucial for effective treatment. Deep learning, particularly convolutional neural networks (CNNs), has shown promise in automating medical image analysis. This project leverages transfer learning to adapt a pre-trained ResNet-18 model for binary classification, inspired by recent advancements in medical image classification [1, 2]. Grad-CAM visualization is included to provide insights into the model's decision-making process, addressing the need for explainability in healthcare AI.

## Dataset

The dataset contains brain MRI images labeled as "Healthy" or "Tumor," with metadata in a CSV file. The dataset is split into training (70%), validation (15%), and test (15%) sets, ensuring stratified sampling to maintain class balance. Data preprocessing includes resizing images to 256x256 pixels, converting to RGB, and normalizing using ImageNet statistics.

## Methodology

- **Model Architecture**: ResNet-18, pre-trained on ImageNet, is fine-tuned by replacing the final fully connected layer with a binary classification head (2 classes: Healthy, Tumor).
- **Training**: The model is trained using the Adam optimizer with a learning rate of 0.001 and cross-entropy loss for 10 epochs. Data augmentation is minimal (resizing and normalization) to preserve medical image features.
- **Evaluation**: Performance is assessed using accuracy, precision, recall, F1-score, and a confusion matrix on the test set.
- **Visualization**: Class distribution and sample images are plotted to understand the dataset. Grad-CAM is optionally applied to visualize regions of interest in predictions, enhancing interpretability [3].
- **Implementation**: The code uses PyTorch for model training, OpenCV for image loading, and scikit-learn for metrics. Grad-CAM is implemented using the `grad-cam` library.

## Key Features

- **Robust Data Handling**: Invalid images are filtered during dataset creation to ensure reliability.
- **Modular Design**: Functions are clearly named (e.g., `train_classifier`, `visualize_gradcam`) and organized for maintainability.
- **Optional Grad-CAM**: Visualization can be enabled via a command-line argument (`--use-gradcam`), making the pipeline flexible for classification-focused or interpretability-focused use cases.
- **Performance Monitoring**: Training and validation losses/accuracies are logged per epoch, and a confusion matrix visualizes test set performance.

## Research Context

This project builds on recent advancements in deep learning for medical imaging:

- **Transfer Learning**: Khan et al. (2020) demonstrated that pre-trained CNNs like ResNet outperform traditional methods in brain tumor classification [1].
- **Interpretability**: Selvaraju et al. (2020) introduced Grad-CAM to visualize CNN attention, crucial for validating medical models [3].
- **Data Efficiency**: Talo et al. (2022) showed that fine-tuning pre-trained models on small medical datasets yields robust results [2].

## Usage

### Prerequisites

- Python 3.8+
- Libraries: `torch`, `torchvision`, `opencv-python`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `scikit-learn`, `grad-cam` (for Grad-CAM)

```bash
pip install torch torchvision opencv-python pandas numpy matplotlib seaborn scikit-learn grad-cam
```

### Running the Script

- Train and evaluate the model:

```bash
python brain_tumor_classifier.py
```

### Outputs

- **Model**: Saved as `brain_tumor_model.pth` for reuse.
- **Figures**: Stored in the `figures` directory:
  - `class_distribution.png`: Bar plot of class distribution.
  - `sample_images.png`: Sample images from each class.
  - `confusion_matrix.png`: Test set confusion matrix.
  - `gradcam_visualization.png` (if enabled): Grad-CAM heatmap for a test image.

## Future Work

- **Data Augmentation**: Incorporate rotations and flips to improve model robustness, as suggested by Talo et al. [2].
- **Advanced Models**: Experiment with EfficientNet or Vision Transformers for potentially higher accuracy.
- **Multi-Class Classification**: Extend to classify tumor types (e.g., glioma, meningioma), aligning with clinical needs.

## References

1. Khan, S. H., et al. (2020). "A Novel Deep Learning Approach for Brain Tumor Classification." _Journal of Medical Imaging_.
2. Talo, M., et al. (2022). "Deep Transfer Learning for Brain Tumor Detection in MRI Images." _Computers in Biology and Medicine_.
3. Selvaraju, R. R., et al. (2020). "Grad-CAM: Visual Explanations from Deep Networks." _International Journal of Computer Vision_.
