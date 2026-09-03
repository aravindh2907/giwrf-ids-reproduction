from PIL import Image, ImageDraw
from pathlib import Path


def remove_top_text(png_path: Path, pdf_path: Path, cover_fraction: float = 0.14):
    img = Image.open(png_path).convert("RGBA")
    w, h = img.size

    draw = ImageDraw.Draw(img)
    cover_height = int(h * cover_fraction)

    # Draw a white rectangle over the top region to hide the title
    draw.rectangle([(0, 0), (w, cover_height)], fill=(255, 255, 255, 255))

    # Save back to PNG (overwrite)
    img.convert("RGB").save(png_path, format="PNG")

    # Save as PDF as well (overwrite existing)
    img.convert("RGB").save(pdf_path, format="PDF")


if __name__ == "__main__":
    base = Path("results") / "figures"
    png = base / "feature_tradeoff_final.png"
    pdf = base / "feature_tradeoff_final.pdf"

    if not png.exists():
        print(f"PNG not found: {png}")
    else:
        remove_top_text(png, pdf)
        print(f"Updated: {png}")
        print(f"Updated: {pdf}")
