import os
import random
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# Set seed for reproducibility
random.seed(42)

class AIvsRealDataset(Dataset):
    """
    A custom PyTorch Dataset class.
    
    In PyTorch, a Dataset represents a collection of data. To write a custom one, 
    we inherit from torch.utils.data.Dataset and implement three methods:
    1. __init__: Initializes directories, image paths, and transforms.
    2. __len__: Returns the total number of samples.
    3. __getitem__: Loads and preprocesses an image at a given index, returning a (tensor, label) pair.
    """
    def __init__(self, file_paths, labels, transform=None, preload=True):
        self.file_paths = file_paths
        self.labels = labels
        self.transform = transform
        self.preload = preload

        if self.preload:
            print(f"Preloading and pre-resizing {len(file_paths)} images into memory...")
            self.images = []
            for path in file_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    # Pre-resize to 128x128. This saves a massive amount of RAM and CPU compute during training!
                    img = img.resize((128, 128))
                    self.images.append(img)
                except Exception as e:
                    print(f"Warning: Failed to load image {path}. Error: {e}")
                    # Fallback to blank image
                    self.images.append(Image.new('RGB', (128, 128), (0, 0, 0)))

    def __len__(self):
        # Returns the total number of images in this split
        return len(self.file_paths)

    def __getitem__(self, idx):
        # 1. Retrieve the preloaded image or load it from disk
        if self.preload:
            image = self.images[idx]
        else:
            img_path = self.file_paths[idx]
            try:
                image = Image.open(img_path).convert('RGB')
            except Exception as e:
                print(f"Warning: Failed to load image {img_path}. Error: {e}")
                image = Image.new('RGB', (128, 128), (0, 0, 0))

        label = self.labels[idx]

        # 2. Apply transformations (like random horizontal flip and normalization)
        if self.transform:
            image = self.transform(image)

        # 3. Return preprocessed image tensor and label
        return image, torch.tensor(label, dtype=torch.float32)


def get_data_splits(ai_dir, real_dir, train_ratio=0.8, val_ratio=0.1):
    """
    Scans directories, collects all image paths, and splits them deterministically
    into Train, Validation, and Test sets.
    """
    supported_extensions = ('.jpg', '.jpeg', '.png', '.webp')
    
    # 1. Scan AI art files (Label = 1.0)
    ai_paths = []
    if os.path.exists(ai_dir):
        for fname in os.listdir(ai_dir):
            if fname.lower().endswith(supported_extensions):
                ai_paths.append(os.path.join(ai_dir, fname))
    else:
         raise FileNotFoundError(f"AI art directory not found at: {ai_dir}")
                
    # 2. Scan Real art files (Label = 0.0)
    real_paths = []
    if os.path.exists(real_dir):
        for fname in os.listdir(real_dir):
            if fname.lower().endswith(supported_extensions):
                real_paths.append(os.path.join(real_dir, fname))
    else:
         raise FileNotFoundError(f"Real art directory not found at: {real_dir}")

    print(f"Found {len(ai_paths)} AI-generated images and {len(real_paths)} real art images.")

    # 3. Pair each path with its label
    all_samples = []
    for path in ai_paths:
        all_samples.append((path, 1)) # 1 represents AI
    for path in real_paths:
        all_samples.append((path, 0)) # 0 represents Real

    # Shuffle the samples deterministically so that every run produces the exact same split
    random.shuffle(all_samples)

    # 4. Split indices
    total_samples = len(all_samples)
    train_end = int(total_samples * train_ratio)
    val_end = train_end + int(total_samples * val_ratio)

    train_samples = all_samples[:train_end]
    val_samples = all_samples[train_end:val_end]
    test_samples = all_samples[val_end:]

    # Separate paths and labels for each split
    train_paths, train_labels = zip(*train_samples) if train_samples else ([], [])
    val_paths, val_labels = zip(*val_samples) if val_samples else ([], [])
    test_paths, test_labels = zip(*test_samples) if test_samples else ([], [])

    return (list(train_paths), list(train_labels)), \
           (list(val_paths), list(val_labels)), \
           (list(test_paths), list(test_labels))


def get_data_loaders(ai_dir, real_dir, batch_size=32, img_size=128, preload=True, normalize=True):
    """
    Prepares and returns PyTorch DataLoader objects for training, validation, and testing.
    """
    # Get the dataset splits
    train_data, val_data, test_data = get_data_splits(ai_dir, real_dir)
    
    # 1. Define Image Transformations
    # Deep learning models expect inputs of a consistent shape and range.
    
    # For Training: We use data augmentation (Random Horizontal Flip, Color Jitter) 
    # to artificially create new training samples and prevent the model from overfitting.
    train_transform_list = [
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        transforms.ToTensor(), # Scales pixels from [0, 255] to [0.0, 1.0] and shifts shape from (H, W, C) to (C, H, W)
    ]
    if normalize:
        train_transform_list.append(
            transforms.Normalize(mean=[0.485, 0.456, 0.406], # Standard ImageNet normalization values
                                 std=[0.229, 0.224, 0.225])
        )
    train_transform = transforms.Compose(train_transform_list)

    # For Validation & Testing: We NEVER augment. We only resize, convert to tensor, and normalize.
    val_test_transform_list = [
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ]
    if normalize:
        val_test_transform_list.append(
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                                 std=[0.229, 0.224, 0.225])
        )
    val_test_transform = transforms.Compose(val_test_transform_list)

    # 2. Instantiate our Custom Datasets
    print("\n--- Train Split ---")
    train_dataset = AIvsRealDataset(train_data[0], train_data[1], transform=train_transform, preload=preload)
    print("\n--- Validation Split ---")
    val_dataset = AIvsRealDataset(val_data[0], val_data[1], transform=val_test_transform, preload=preload)
    print("\n--- Test Split ---")
    test_dataset = AIvsRealDataset(test_data[0], test_data[1], transform=val_test_transform, preload=preload)

    # 3. Create DataLoaders
    # A DataLoader wraps a Dataset and automatically provides mini-batches, shuffling,
    # and multi-process loading. Shuffling is crucial for training so the model doesn't learn ordering bias.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    print(f"Data Loaders Ready: Train={len(train_dataset)} samples ({len(train_loader)} batches), "
          f"Val={len(val_dataset)} samples ({len(val_loader)} batches), "
          f"Test={len(test_dataset)} samples ({len(test_loader)} batches)")

    return train_loader, val_loader, test_loader


if __name__ == '__main__':
    # Test dataset loading and print shapes of a batch
    print("Testing Dataset Pipeline...")
    ai_dir = "AiArtData"
    real_dir = "RealArt"
    
    train_loader, val_loader, test_loader = get_data_loaders(ai_dir, real_dir, batch_size=16)
    
    # Get a single batch of training data
    images, labels = next(iter(train_loader))
    print("\nBatch Verification:")
    print(f"Images batch tensor shape (Batch size, Channels, Height, Width): {images.shape}")
    print(f"Labels batch tensor shape: {labels.shape}")
    print(f"Labels content: {labels}")
