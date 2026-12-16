from pathlib import Path

from torchvision.datasets import ImageFolder


class MidjourneyDalleImageFolder(ImageFolder):
    """ImageFolder with the project's label convention: real=0, fake=1."""

    def find_classes(self, directory: str) -> tuple[list[str], dict[str, int]]:
        classes, _ = super().find_classes(directory)
        expected_classes = {"real", "fake"}
        if set(classes) != expected_classes:
            raise ValueError(
                f"Expected exactly the 'real' and 'fake' folders in {directory}, "
                f"found {classes}"
            )
        ordered_classes = ["real", "fake"]
        return ordered_classes, {name: index for index, name in enumerate(ordered_classes)}


def create_midjourney_dataset(
    images_dir: str | Path, transform=None
) -> MidjourneyDalleImageFolder:
    return MidjourneyDalleImageFolder(str(images_dir), transform=transform)
