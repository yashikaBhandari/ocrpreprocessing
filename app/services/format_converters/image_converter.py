from pathlib import Path
from typing import Optional, Literal, Union
import cv2


ImageFormat = Literal["jpg", "jpeg", "png"]


def convert_image_format(
    image_path: Union[str, Path],
    target_format: ImageFormat,
    output_root_dir: Optional[Union[str, Path]] = None
) -> Path:
    """
    Converts an image to a specified format and saves it in a directory named after the image file.

    Args:
        image_path (Union[str, Path]): Path to the input image file.
        target_format (Literal["jpg", "jpeg", "png"]): Desired output image format.
        output_root_dir (Union[str, Path], optional): Root directory to store the output. Defaults to image directory.

    Returns:
        Path: Path to the converted image.

    Raises:
        FileNotFoundError: If input image does not exist.
        ValueError: If file is not a valid image.
    """
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image file not found: {image_path}")
    if image_path.suffix.lower().strip(".") not in {"jpg", "jpeg", "png"}:
        raise ValueError(f"Unsupported file format: {image_path.suffix}")

    # Load image
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # Define output folder and path
    output_root_dir = Path(output_root_dir) if output_root_dir else image_path.parent
    output_dir = output_root_dir / image_path.stem
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / f"{image_path.stem}.{target_format}"
    success = cv2.imwrite(str(output_path), image)

    if not success:
        raise RuntimeError(f"Failed to write image to: {output_path}")

    return output_path
