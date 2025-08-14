import os
import pandas as pd
from sklearn.model_selection import train_test_split
import cv2


def load_and_split_data(metadata_path, dataset_dir, test_size=0.15, val_size=0.15, random_state=42):
    """Load and split dataset into train, validation, and test sets."""
    metadata = pd.read_csv(metadata_path)
    image_paths = []
    labels = []
    for _, row in metadata.iterrows():
        subfolder = "Brain Tumor" if row['class'] == 'tumor' else "Healthy"
        image_path = os.path.join(dataset_dir, subfolder, row['image'])
        if os.path.exists(image_path) and cv2.imread(image_path) is not None:
            image_paths.append(image_path)
            labels.append(1 if row['class'] == 'tumor' else 0)

    train_val_paths, test_paths, train_val_labels, test_labels = train_test_split(
        image_paths, labels, test_size=test_size, stratify=labels, random_state=random_state
    )
    val_proportion = val_size / (1 - test_size)
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        train_val_paths, train_val_labels, test_size=val_proportion,
        stratify=train_val_labels, random_state=random_state
    )

    return {
        'train': {'image_paths': train_paths, 'labels': train_labels},
        'validation': {'image_paths': val_paths, 'labels': val_labels},
        'test': {'image_paths': test_paths, 'labels': test_labels}
    }
