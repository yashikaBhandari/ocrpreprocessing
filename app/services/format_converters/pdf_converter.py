from pathlib import Path
from typing import List, Optional, Literal, Union
from concurrent.futures import ProcessPoolExecutor, as_completed
import fitz  # PyMuPDF
import os


def render_page_task(args):
    pdf_path, page_num, image_format, output_dir, dpi = args
    try:
        doc = fitz.open(pdf_path)
        page = doc.load_page(page_num)
        pix = page.get_pixmap(dpi=dpi)
        output_path = Path(output_dir) / f"page_{page_num + 1}.{image_format}"
        pix.save(str(output_path))
        return page_num, str(output_path)
    except Exception as e:
        return page_num, f"ERROR: {e}"


def pdf_to_images(
    pdf_path: Union[str, Path],
    image_format: Literal["jpg", "png", "jpeg"],
    output_root_dir: Optional[Union[str, Path]] = None,
    dpi: int = 300,
    max_workers: int = os.cpu_count() or 4
) -> List[Path]:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError("Only .pdf files are supported.")

    output_root_dir = Path(output_root_dir) if output_root_dir else pdf_path.parent
    output_dir = output_root_dir / "converted_images"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get number of pages without keeping the file open
    with fitz.open(pdf_path) as doc:
        total_pages = len(doc)

    tasks = [
        (str(pdf_path), page_num, image_format, str(output_dir), dpi)
        for page_num in range(total_pages)
    ]

    results = [None] * total_pages

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(render_page_task, task): task[1] for task in tasks}

        for future in as_completed(futures):
            page_num, result = future.result()
            if isinstance(result, str) and result.startswith("ERROR"):
                print(f"❌ Failed to render page {page_num + 1}: {result}")
                continue
            results[page_num] = Path(result)

    # Filter out any failed pages
    return [p for p in results if p is not None]
