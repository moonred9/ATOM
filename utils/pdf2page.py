import fitz
import os
from PIL import Image
def pdf_pages_to_images(pdf_path: str, pages_1based, dpi: int = 300, out_dir: str = None, **kargs):
    """
    pages_1based: e.g., [1, 3, 10] (1-based page numbers)
    Returns: List[PIL.Image.Image], or a list of saved image paths if out_dir is not None.
    """
    doc = fitz.open(pdf_path)

    # dpi -> zoom (default PDF is 72 dpi)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    results = []
    for p in pages_1based:
        page_index = p - 1  # Convert to 0-based index
        if page_index < 0 or page_index >= doc.page_count:
            continue

        page = doc.load_page(page_index)
        pix = page.get_pixmap(matrix=mat, alpha=False)

        # pix -> PIL Image
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"page_{p:04d}.png")
            img.save(out_path)
            results.append(out_path)
        else:
            results.append(img)

    doc.close()
    return results
