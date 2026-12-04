import json, os, cv2
from prescription_ocr import process_prescription
from enhanced_ocr import ocr_engine, preprocess_image

img_path = r'D:\MediScribe-OCR-main\uploads\1791602601_prescription.jpeg'
print("Checking image exists:", os.path.exists(img_path))

img = cv2.imread(img_path)
print("Image shape:", img.shape if img is not None else None)

# Run direct PaddleOCR on raw image
raw_ocr = ocr_engine.ocr(img_path, cls=True)
print("Raw PaddleOCR result count:", len(raw_ocr) if raw_ocr else 0)
if raw_ocr and raw_ocr[0]:
    print("Detected lines count on raw image:", len(raw_ocr[0]))
    for l in raw_ocr[0][:10]:
        print("  Line:", l[1])
else:
    print("NO lines detected on raw image!")

# Run process_prescription
res = process_prescription(img_path)
print("\nprocess_prescription result:")
print("raw_text length:", len(res.get('raw_text', '')))
print("raw_text content:\n", res.get('raw_text', ''))
print("error:", res.get('error'))

from nlp_prescription_parser import parse_prescription_text_into_structured_items
raw_text = res.get('raw_text', '')
raw_lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
print("raw_lines count:", len(raw_lines))
for idx, l in enumerate(raw_lines):
    print(f"  {idx}: {l}")

parsed = parse_prescription_text_into_structured_items(raw_text)
print("\nStructured parser result count:", len(parsed.get('items', [])))
for item in parsed.get('items', []):
    print("Item:", item)
