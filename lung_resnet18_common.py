from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "saved_models" / "lung" / "resnet18_224_best.pth"
TEST_DIR = PROJECT_ROOT / "lung_xray_224" / "lung_xray_clean_512" / "test"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "lung_resnet18_224_analysis"

IMAGE_SIZE = 224
CONTENT_SIZE = 200
BATCH_SIZE = 16
NUM_WORKERS = 0  # Windows-safe
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ResizeWithPadding:
    """Resize image proportionally into a centered 224x224 black canvas."""
    def __call__(self, image):
        image = image.convert("RGB")
        image.thumbnail((CONTENT_SIZE, CONTENT_SIZE), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
        x = (IMAGE_SIZE - image.width) // 2
        y = (IMAGE_SIZE - image.height) // 2
        canvas.paste(image, (x, y))
        return canvas


def get_transform():
    return transforms.Compose([
        ResizeWithPadding(),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_model_and_dataset():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT_PATH}")
    if not TEST_DIR.is_dir():
        raise FileNotFoundError(f"Test folder not found: {TEST_DIR}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)

    if isinstance(checkpoint, dict):
        state_dict = checkpoint.get(
            "model_state_dict",
            checkpoint.get("state_dict", checkpoint.get("model", checkpoint))
        )
        checkpoint_classes = checkpoint.get("classes", checkpoint.get("class_names"))
    else:
        state_dict = checkpoint
        checkpoint_classes = None

    if not isinstance(state_dict, dict):
        raise TypeError("Could not find a valid model state_dict in the checkpoint.")

    # Handle checkpoints saved from DataParallel.
    state_dict = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }

    dataset = datasets.ImageFolder(TEST_DIR, transform=get_transform())
    if len(dataset) == 0:
        raise RuntimeError(f"No test images found in {TEST_DIR}")

    if checkpoint_classes is not None:
        checkpoint_classes = list(checkpoint_classes)
        if checkpoint_classes != dataset.classes:
            raise ValueError(
                "Class-order mismatch!\n"
                f"Checkpoint classes: {checkpoint_classes}\n"
                f"Test folder classes: {dataset.classes}\n"
                "Do not evaluate until the class mapping is reconciled."
            )

    classes = dataset.classes
    if classes != ["Cancer", "NORMAL"]:
        raise ValueError(
            f"Expected folders/classes ['Cancer', 'NORMAL'], found {classes}"
        )

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(state_dict, strict=True)
    model.to(device)
    model.eval()

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return model, dataset, loader, device, classes


def get_checkpoint_metadata():
    return {
        "checkpoint": str(CHECKPOINT_PATH),
        "test_directory": str(TEST_DIR),
        "output_directory": str(OUTPUT_DIR),
        "image_size": IMAGE_SIZE,
        "classes": ["Cancer", "NORMAL"],
    }
