import torch
from torchvision import datasets, transforms
from torch.utils.data import random_split, Subset

DATASET_PATH = r"C:\Users\User\Downloads\W2 datset"

BATCH_SIZE = 64
RANDOM_SEED = 42

# Normal preprocessing
basic_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Training augmentation
augmentation_transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((48, 48)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=10),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def load_datasets(augmentation=False):

    # Load dataset without transform first
    full_dataset = datasets.ImageFolder(
        root=DATASET_PATH + r"\train",
        transform=None
    )

    class_names = full_dataset.classes

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size

    generator = torch.Generator().manual_seed(RANDOM_SEED)

    train_indices, val_indices = random_split(
        range(len(full_dataset)),
        [train_size, val_size],
        generator=generator
    )

    # Separate dataset objects to avoid shared transforms
    train_base = datasets.ImageFolder(
        root=DATASET_PATH + r"\train",
        transform=augmentation_transform if augmentation else basic_transform
    )

    val_base = datasets.ImageFolder(
        root=DATASET_PATH + r"\train",
        transform=basic_transform
    )

    train_dataset = Subset(train_base, train_indices.indices)
    val_dataset = Subset(val_base, val_indices.indices)

    test_dataset = datasets.ImageFolder(
        root=DATASET_PATH + r"\test",
        transform=basic_transform
    )

    return train_dataset, val_dataset, test_dataset, class_names


if __name__ == "__main__":

    train_data, val_data, test_data, classes = load_datasets()

    print("Dataset Loaded Successfully!")
    print("Classes:", classes)
    print("Training samples:", len(train_data))
    print("Validation samples:", len(val_data))
    print("Test samples:", len(test_data))