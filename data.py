
import random
import glob
from pathlib import Path
import cv2
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


def split_dataset(dirs, train_ratio=0.85, use_full_dataset=True):
    """
    Split dataset into training and testing paths.
    
    Args:
        dirs (list): List of directories containing images.
        train_ratio (float): Ratio of training data.
        use_full_dataset (bool or int): If True, use all data. 
                                        If int, randomly select that many samples.

    Returns:
        (train_files, test_files): Lists of file paths.
    """
    train_files, test_files = [], []

    for d in dirs:
        images = list(Path(d).glob("*.jpg"))

        if not use_full_dataset:
            if isinstance(use_full_dataset, int):
                images = random.sample(images, min(use_full_dataset, len(images)))
            else:
                raise ValueError("use_full_dataset should be True or an integer.")

        train_count = int(train_ratio * len(images))
        train_data = random.sample(images, k=train_count)
        test_data = list(set(images) - set(train_data))

        train_files.extend(train_data)
        test_files.extend(test_data)

    return train_files, test_files


class SaliencyDataset(Dataset):
    """
    Custom dataset for saliency map prediction.
    Each sample returns (image, mask).
    """

    def __init__(self, img_files):
        self.img_files = [Path(f) for f in img_files]
        self.mask_files = [f.as_posix().replace("Stimuli", "FIXATIONMAPS") for f in self.img_files]

        self.transforms = {
            "image": transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((240, 320)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
            ]),
            "mask": transforms.Compose([
                transforms.ToPILImage(),
                transforms.Resize((236, 316)),
                transforms.ToTensor(),
                transforms.Normalize(mean=(0.5,), std=(0.5,))
            ])
        }

    def __getitem__(self, index):
        img_path = str(self.img_files[index])
        mask_path = str(self.mask_files[index])

        # Load image and mask
        image = cv2.imread(img_path)       # BGR
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, 0)    # grayscale

        image = self.transforms["image"](image)
        mask = self.transforms["mask"](mask)

        return image, mask

    def __len__(self):
        return len(self.img_files)


def create_dataloaders(train_dataset, test_dataset, batch_size=2, num_workers=1):
    """
    Create DataLoaders for train and test sets.
    """
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    return train_loader, test_loader
