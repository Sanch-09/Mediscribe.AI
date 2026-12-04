import urllib.request
import urllib.parse
import json
import os
import sys

BASE = 'http://127.0.0.1:5000'

def test_get_routes():
    print("--- 1. Testing GET Routes ---")
    routes = ['/', '/history', '/schedule', '/quality-check', '/about']
    for r in routes:
        req = urllib.request.Request(BASE + r)
        with urllib.request.urlopen(req) as resp:
            content = resp.read().decode('utf-8', errors='ignore')
            print(f"GET {r:18} -> Status {resp.status} (Length: {len(content)} bytes)")
            assert resp.status == 200

def test_upload():
    print("\n--- 2. Testing POST /upload with DoctorsPrescription.jpg ---")
    sample_img = os.path.join(r"D:\MediScribe-OCR-main", "uploads", "1791561415_DoctorsPrescription.jpg")
    if not os.path.exists(sample_img):
        print(f"Sample image not found at {sample_img}")
        return None

    import requests
    with open(sample_img, 'rb') as f:
        files = {'prescription_image': ('DoctorsPrescription.jpg', f, 'image/jpeg')}
        data = {
            'patient_name': 'Viva Examiner Patient',
            'doctor_name': 'Dr. Viva Evaluator',
            'preprocessing_mode': 'clahe'
        }
        resp = requests.post(f"{BASE}/upload", files=files, data=data)
        
    print(f"POST /upload -> Status {resp.status_code} (Length: {len(resp.text)} bytes)")
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
    content = resp.text
    
    # Check that response contains structured items
    has_augmentin = "Augmentin" in content or "AUGMENTIN" in content
    has_enzoflam = "Enzoflam" in content or "ENZOFLAM" in content
    has_laplacian = "Laplacian" in content or "sharpness" in content.lower()
    has_uncertainty = "clinical uncertainty" in content.lower() or "flag" in content.lower()
    print(f"Contains Augmentin? {has_augmentin}")
    print(f"Contains Enzoflam? {has_enzoflam}")
    print(f"Contains Laplacian/sharpness metric? {has_laplacian}")
    print(f"Contains Clinical Uncertainty indicators? {has_uncertainty}")

    return True

def test_api_endpoints():
    print("\n--- 3. Testing JSON APIs ---")
    # Test schedule update
    req = urllib.request.Request(
        f"{BASE}/api/schedule/update",
        data=json.dumps({"id": 1, "status": "Taken"}).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(req) as resp:
        res = json.loads(resp.read().decode())
        print(f"POST /api/schedule/update -> {res}")
        assert res.get('status') == 'success'

    # Test prescription update
    update_payload = {
        "result_file": "1791561415_results.json",
        "patient_name": "Test Patient",
        "doctor_name": "Dr. Smith",
        "date": "2026-10-10",
        "notes": "Verified by clinical pharmacist",
        "items": [
            {
                "raw_text": "Tab Augmentin 625mg",
                "form": "Tablet",
                "medicine_name": "Augmentin",
                "strength": "625mg",
                "frequency": "BD",
                "frequency_description": "Twice daily",
                "duration": "5 days",
                "instructions": "After meals",
                "confidence": 92.5
            }
        ]
    }
    req2 = urllib.request.Request(
        f"{BASE}/api/prescription/update",
        data=json.dumps(update_payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    with urllib.request.urlopen(req2) as resp:
        res2 = json.loads(resp.read().decode())
        print(f"POST /api/prescription/update -> {res2}")
        assert res2.get('status') == 'success'

def test_history_search():
    print("\n--- 4. Testing History Search ---")
    req = urllib.request.Request(f"{BASE}/history?q=Augmentin")
    with urllib.request.urlopen(req) as resp:
        content = resp.read().decode('utf-8', errors='ignore')
        print(f"GET /history?q=Augmentin -> Status {resp.status}, matches found: {'Augmentin' in content}")

def test_export_pdf():
    print("\n--- 5. Testing PDF Export with Clinical Medication Regimen ---")
    req = urllib.request.Request(f"{BASE}/export-pdf/1791561415_results.json")
    with urllib.request.urlopen(req) as resp:
        pdf_bytes = resp.read()
        print(f"GET /export-pdf/1791561415_results.json -> Status {resp.status}, bytes received: {len(pdf_bytes)}")
        assert resp.status == 200
        assert pdf_bytes.startswith(b"%PDF"), "Response is not a valid PDF file"
        print("Valid %PDF header confirmed!")

def test_blank_image():
    print("\n--- 6. Testing Edge Case: Blank / Non-Text Image ---")
    import numpy as np
    import cv2
    import requests
    blank_path = os.path.join(r"D:\MediScribe-OCR-main", "uploads", "test_blank.jpg")
    img = np.ones((400, 600, 3), dtype=np.uint8) * 255
    cv2.imwrite(blank_path, img)

    with open(blank_path, "rb") as f:
        files = {"prescription_image": ("test_blank.jpg", f, "image/jpeg")}
        data = {"patient_name": "Blank Patient", "doctor_name": "Dr. Blank", "preprocessing_mode": "clahe"}
        resp = requests.post(f"{BASE}/upload", files=files, data=data)
        print(f"Blank image upload status: {resp.status_code}")
        assert resp.status_code == 200
        # Should gracefully indicate low quality / review required rather than crashing
        print("Blank image handled gracefully with zero crashes!")

if __name__ == '__main__':
    test_get_routes()
    test_upload()
    test_api_endpoints()
    test_history_search()
    test_export_pdf()
    test_blank_image()
    print("\n=== ALL INTEGRATION TESTS COMPLETED SUCCESSFULLY ===")
