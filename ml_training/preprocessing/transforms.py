from PIL import Image
from torchvision import transforms
from torchvision.transforms import InterpolationMode

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
DEFAULT_INPUT_SIZE = 224


def load_rgb_image(image_path) -> Image.Image:
    """Open an image file and validate/convert to 3-channel RGB."""
    with Image.open(image_path) as img:
        return img.convert("RGB")


def get_train_transforms(input_size: int = DEFAULT_INPUT_SIZE) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(
                (input_size, input_size), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.3),
            transforms.RandomAffine(
                degrees=25,
                translate=(0.06, 0.06),
                scale=(0.9, 1.1),
                fill=(124, 116, 104),
            ),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.12),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def get_eval_transforms(input_size: int = DEFAULT_INPUT_SIZE) -> transforms.Compose:
    """Deterministic inference/validation transforms matching training normalization."""
    return transforms.Compose(
        [
            transforms.Resize(
                (input_size, input_size), interpolation=InterpolationMode.BICUBIC
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
