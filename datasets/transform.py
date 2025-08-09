import cv2
import numpy as np
import torchvision
from torchvision.transforms import InterpolationMode


BICUBIC = InterpolationMode.BICUBIC


def _convert_image_to_rgb(image):
    return image.convert("RGB")


class GaussianBlur:
    def __init__(self, kernel_size, x_min=0.1, x_max=2.0):
        self.min = x_min
        self.max = x_max
        self.kernel_size = kernel_size
        if self.kernel_size % 2 == 0:
            self.kernel_size = self.kernel_size + 1

    def __call__(self, sample):
        sample = np.array(sample)
        prob = np.random.random_sample()
        if prob < 0.5:
            sigma = (self.max - self.min) * np.random.random_sample() + self.min
            sample = cv2.GaussianBlur(sample, (self.kernel_size, self.kernel_size), sigma)
        return sample


class First_stage_Transforms:
    def __init__(self, size, mean=None, std=None):

        # self.train_transform = [
        #     torchvision.transforms.Resize(size=(size, size)),
        #     torchvision.transforms.RandomApply([torchvision.transforms.RandomCrop(size=size)],
        #                                        p=0.5),
        #     torchvision.transforms.RandomApply([GaussianBlur(kernel_size=int(0.1 * size))],
        #                                        p=0.5),
        #     torchvision.transforms.ToTensor(),
        # ]

        self.train_transform = [
            torchvision.transforms.RandomResizedCrop(size=(size, size), scale=(0.2, 1.0)),
            torchvision.transforms.RandomApply([torchvision.transforms.RandomHorizontalFlip()],
                                               p=0.5),
            torchvision.transforms.RandomApply([GaussianBlur(kernel_size=int(0.1 * size))],
                                               p=0.5),
            torchvision.transforms.ToTensor(),
        ]

        # resisc45 pre train
        # self.train_transform = [
        #     torchvision.transforms.Resize(size=(size, size)),
        #     torchvision.transforms.RandomResizedCrop(size=size, scale=(0.2, 1.0)),
        #     torchvision.transforms.RandomHorizontalFlip(p=0.5),
        #     torchvision.transforms.RandomApply([torchvision.transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)],
        #                                        p=0.8),
        #     torchvision.transforms.RandomGrayscale(p=0.2),
        #     torchvision.transforms.ToTensor(),
        # ]

        self.test_transform = [
            torchvision.transforms.Resize(size=(size, size)),
            torchvision.transforms.ToTensor(),
        ]
        if mean and std:
            self.train_transform.append(torchvision.transforms.Normalize(mean=mean, std=std))
            self.test_transform.append(torchvision.transforms.Normalize(mean=mean, std=std))
        self.train_transform = torchvision.transforms.Compose(self.train_transform)
        self.test_transform = torchvision.transforms.Compose(self.test_transform)

    def __call__(self, x):
        return [self.train_transform(x), self.train_transform(x)]


class Second_stage_Transforms:
    def __init__(self, size, mean=None, std=None):

        self.clip_transforms = torchvision.transforms.Compose(
            [
                torchvision.transforms.Resize(256, interpolation=BICUBIC),
                torchvision.transforms.CenterCrop(224),
                _convert_image_to_rgb,
                torchvision.transforms.RandomHorizontalFlip(),
                torchvision.transforms.ToTensor(),
                torchvision.transforms.Normalize(
                    (0.48145466, 0.4578275, 0.40821073),
                    (0.26862954, 0.26130258, 0.27577711),
                ),
            ]
        )

    def __call__(self, x):
        return self.clip_transforms(x)
