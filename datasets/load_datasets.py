import os
import torch
import numpy as np

from PIL import Image
from torch.utils import data
from torchvision import datasets


def load_datasets(dataset_name, dataset_dir, x_transform=None):
    if dataset_name == "cifar10_train" or dataset_name == "cifar10":
        dataset = My_CIFAR10(root=dataset_dir, download=False, train=True, transform=x_transform)
    elif dataset_name == "cifar10_val":
        dataset = My_CIFAR10(root=dataset_dir, download=False, train=False, transform=x_transform)
    elif dataset_name == "cifar100_train" or dataset_name == "cifar100" or dataset_name == "cifar20":
        dataset = My_CIFAR100(root=dataset_dir, download=False, train=True, transform=x_transform)
    elif dataset_name == "cifar100_val":
        dataset = My_CIFAR100(root=dataset_dir, download=False, train=False, transform=x_transform)
    elif dataset_name == "stl10_train" or dataset_name == "stl10":
        dataset = My_STL10(root=dataset_dir, download=False, split="train", transform=x_transform)
    elif dataset_name == "stl10_val":
        dataset = My_STL10(root=dataset_dir, download=False, split="test", transform=x_transform)
    elif dataset_name == "CUB200":
        dataset = My_ImageFolder(root=dataset_dir, transform=x_transform)
    elif dataset_name == "imagenet_dog":
        dataset = My_ImageFolder(root=dataset_dir, transform=x_transform)
    elif dataset_name == "imagenet_10":
        dataset = My_ImageFolder(root=dataset_dir, transform=x_transform)
    elif dataset_name == "imagenet_100":
        dataset = My_ImageFolder(root=dataset_dir, transform=x_transform)
    elif dataset_name == "tiny_imagenet":
        dataset = My_ImageFolder(root=dataset_dir, transform=x_transform)
    elif dataset_name == "HAM10000":
        dataset = HAM10000(dataset_dir, "labels", x_transform)
    elif dataset_name == "DTD":
        dataset = My_ImageFolder(root=dataset_dir, transform=x_transform)
    elif dataset_name == "RESISC45":
        dataset = My_ImageFolder(root=dataset_dir, transform=x_transform)
    else:
        raise NotImplementedError
    return dataset


class My_CIFAR10(datasets.CIFAR10):
    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        return img, target, index


class My_CIFAR100(datasets.CIFAR100):
    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        return img, target, index


class My_STL10(datasets.STL10):
    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        return img, target, index


class My_ImageFolder(datasets.ImageFolder):
    def __getitem__(self, index):
        img, target = super().__getitem__(index)
        return img, target, index


class HAM10000(data.Dataset):
    def __init__(self, root_dir, subset_name, transform=None):
        file_dir = "{}.txt".format(subset_name)
        file_dir = os.path.join(root_dir, file_dir)
        self.data_dir = open(file_dir).readlines()
        self.transform = transform

        self.classes = ["actinic keratoses", "basal cell carcinoma", "benign keratosis-like lesions",
                        "dermatofibroma", "melanoma", "melanocytic nevi", "vascular lesions"]

    def __getitem__(self, index):
        img_dir, label = self.data_dir[index].split()
        img = Image.open(img_dir)
        if self.transform is not None:
            img = self.transform(img)
        label = torch.tensor(np.int64(label)).long()

        return img, label, index

    def __len__(self):
        return len(self.data_dir)
