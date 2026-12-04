import json
from nlp_prescription_parser import parse_prescription_text_into_structured_items, assess_image_quality

with open('D:/MediScribe-OCR-main/results/1791566657_results.json', 'r') as f:
    res = json.load(f)

raw_text = res.get('raw_text', '')
parsed = parse_prescription_text_into_structured_items(raw_text)

print("--- STRUCTURED EXTRACTION ---")
print("Status:", parsed['quality_status'])
print("Confidence:", parsed['overall_confidence'])
print("Extracted Items Count:", len(parsed['items']))
for it in parsed['items']:
    print(f"[{it['form']}] {it['medicine_name']} -> {it['standardized_candidate']} | Str: {it['strength']} | Freq: {it['frequency']} | Dur: {it['duration']} | Inst: {it['instructions']} | Status: {it['status']}")
    print(f"  Flags: {it['uncertainty_flags']}")

quality = assess_image_quality('D:/MediScribe-OCR-main/uploads/1791561415_DoctorsPrescription.jpg')
print("\n--- IMAGE QUALITY METRICS ---")
print(quality)
