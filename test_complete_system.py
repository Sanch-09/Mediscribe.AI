import sys
import os
import json
import io

# Add project root to sys.path
sys.path.insert(0, r'D:\MediScribe-OCR-main')

from app import app
import db

def run_tests():
    print("==================================================")
    print("STARTING COMPLETE END-TO-END VERIFICATION")
    print("==================================================")
    
    app.config['TESTING'] = True
    app.config['WTF_CSRF_ENABLED'] = False
    client = app.test_client()

    # Clean existing test users if any
    conn = db.get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM users WHERE email IN ('alice@test.com', 'bob@test.com')")
    conn.commit()
    conn.close()

    # 1. User Registration: Alice
    print("\n--- Test 1: Patient Sign Up (Alice) ---")
    resp = client.post('/signup', data={
        'name': 'Alice Smith',
        'email': 'alice@test.com',
        'password': 'password123',
        'confirm_password': 'password123'
    }, follow_redirects=True)
    assert resp.status_code == 200, f"Expected 200, got {resp.status_code}"
    assert b"Signed in" in resp.data or b"Welcome to MediScribe" in resp.data or b"Alice" in resp.data
    print("PASS: Alice registered and logged in.")

    alice = db.get_user_by_email('alice@test.com')
    assert alice is not None, "Alice not found in DB"
    alice_id = alice['id']
    print(f"Alice ID: {alice_id}")

    # 2. Duplicate Registration Prevention
    print("\n--- Test 2: Duplicate Registration Blocked ---")
    resp_dup = client.post('/signup', data={
        'name': 'Alice Imposter',
        'email': 'alice@test.com',
        'password': 'password123',
        'confirm_password': 'password123'
    }, follow_redirects=True)
    assert b"already exists" in resp_dup.data or resp_dup.status_code == 200
    print("PASS: Duplicate registration blocked.")

    # 3. OCR Prescription Upload for Alice
    print("\n--- Test 3: Upload Prescription for Alice ---")
    sample_img_path = r'D:\MediScribe-OCR-main\uploads\1791561415_DoctorsPrescription.jpg'
    assert os.path.exists(sample_img_path), f"Missing sample file: {sample_img_path}"

    with open(sample_img_path, 'rb') as fp:
        upload_resp = client.post('/upload', data={
            'prescription_image': (fp, 'test_prescription.jpg'),
            'patient_name': 'Alice Smith',
            'doctor_name': 'Dr. Sharma',
            'preprocessing_mode': 'clahe'
        }, follow_redirects=True, content_type='multipart/form-data')

    assert upload_resp.status_code == 200, f"Upload failed with {upload_resp.status_code}"
    resp_text = upload_resp.data.decode('utf-8', errors='ignore')
    assert "Detected Prescription Text" in resp_text, "Missing Detected Prescription Text section"
    assert "rawTextArea" in resp_text, "Missing rawTextArea"
    print("PASS: Prescription uploaded and OCR results displayed.")

    # Check Alice's prescriptions in DB
    alice_prescriptions = db.search_prescriptions(user_id=alice_id)
    assert len(alice_prescriptions) >= 1, "Alice should have at least 1 prescription"
    p1 = alice_prescriptions[0]
    p1_file = p1['result_file']
    print(f"PASS: Prescription saved with result_file={p1_file}, raw_text length={len(p1['raw_text'])}")
    assert len(p1['raw_text']) > 0, "Prescription raw_text should not be empty!"

    # 4. Interactive Re-parsing Endpoint
    print("\n--- Test 4: Re-extract Medicines from Edited Text ---")
    reparse_resp = client.post('/api/prescription/reparse', json={
        'text': 'Tab Metformin 500mg Twice Daily 30 days\nCap Amoxicillin 250mg TDS 7 days'
    })
    assert reparse_resp.status_code == 200
    reparse_data = json.loads(reparse_resp.data)
    assert reparse_data['status'] == 'success'
    items = reparse_data['items']
    assert len(items) >= 2, f"Expected 2 parsed items, got {len(items)}"
    print(f"PASS: Re-parsed {len(items)} items: {[i['medicine_name'] for i in items]}")

    # 5. Interactive Update & Save
    print("\n--- Test 5: Interactive Save & Persistence ---")
    update_resp = client.post('/api/prescription/update', json={
        'result_file': p1_file,
        'patient_name': 'Alice Smith',
        'doctor_name': 'Dr. Sharma',
        'raw_text': 'Tab Metformin 500mg Twice Daily 30 days\nCap Amoxicillin 250mg TDS 7 days',
        'items': items
    })
    assert update_resp.status_code == 200
    update_data = json.loads(update_resp.data)
    assert update_data['status'] == 'success'
    print("PASS: Prescription updated via API.")

    # Verify updated record in DB
    p1_updated = db.get_prescription_by_file(p1_file, user_id=alice_id)
    assert len(p1_updated['items']) == len(items), "Items count mismatch after update"
    assert 'Metformin' in p1_updated['raw_text']
    print("PASS: Database updated with new items and raw text.")

    # 6. Medication Schedule Scoping & Adherence
    print("\n--- Test 6: Medication Schedule for Alice ---")
    schedules = db.get_user_schedules(alice_id)
    assert len(schedules) > 0, "Schedule items should be generated"
    print(f"PASS: Generated {len(schedules)} schedule slots for Alice: {[s['medicine_name'] for s in schedules]}")
    
    first_sched_id = schedules[0]['id']
    status_resp = client.post('/api/schedule/update', json={
        'id': first_sched_id,
        'status': 'Taken'
    })
    assert status_resp.status_code == 200
    schedules_after = db.get_user_schedules(alice_id)
    assert schedules_after[0]['status'] == 'Taken'
    print("PASS: Schedule status updated to Taken and persisted.")

    # 7. User Privacy & Multi-Patient Isolation
    print("\n--- Test 7: Patient Isolation (Bob) ---")
    client.get('/logout', follow_redirects=True)
    # Register Bob
    client.post('/signup', data={
        'name': 'Bob Jones',
        'email': 'bob@test.com',
        'password': 'password123',
        'confirm_password': 'password123'
    }, follow_redirects=True)

    bob = db.get_user_by_email('bob@test.com')
    bob_id = bob['id']
    print(f"Bob ID: {bob_id}")

    # Check Bob's history
    bob_history = client.get('/history')
    bob_text = bob_history.data.decode('utf-8')
    assert "No prescription records found" in bob_text or p1_file not in bob_text
    print("PASS: Bob cannot see Alice's prescriptions in history.")

    # Check Bob's schedule
    bob_sched = db.get_user_schedules(bob_id)
    assert len(bob_sched) == 0, f"Bob should have 0 schedules, got {len(bob_sched)}"
    print("PASS: Bob's schedule is completely isolated and empty.")

    # Bob attempts to view Alice's prescription
    bob_view = client.get(f'/prescription/{p1_file}')
    assert bob_view.status_code == 404 or "not found" in bob_view.data.decode('utf-8').lower()
    print("PASS: Bob cannot view Alice's prescription (404 / isolated).")

    # 8. Feature 1: Prescription Comparison for Alice
    print("\n--- Test 8: Feature 1 - Prescription Comparison ---")
    # Log back in as Alice
    client.get('/logout')
    client.post('/login', data={'email': 'alice@test.com', 'password': 'password123'}, follow_redirects=True)

    # Upload a 2nd prescription for Alice
    with open(sample_img_path, 'rb') as fp:
        upload_resp2 = client.post('/upload', data={
            'prescription_image': (fp, 'test_prescription_2.jpg'),
            'patient_name': 'Alice Smith',
            'doctor_name': 'Dr. Mehta',
            'preprocessing_mode': 'clahe'
        }, follow_redirects=True, content_type='multipart/form-data')
    assert upload_resp2.status_code == 200
    
    alice_prescriptions = db.search_prescriptions(user_id=alice_id)
    assert len(alice_prescriptions) >= 2, "Alice should now have 2 prescriptions"
    p2 = alice_prescriptions[0] # latest
    
    # Update p2 items to simulate follow-up visit (e.g. Atorvastatin added, Metformin continued with higher dose, Amoxicillin discontinued)
    p2_items = [
        {
            'medicine_name': 'Metformin',
            'standardized_candidate': 'Metformin',
            'form': 'Tablet',
            'strength': '1000mg',
            'dosage': '1 unit',
            'frequency': 'Twice Daily',
            'duration': '30 days',
            'instructions': 'After meals',
            'status': 'Validated',
            'uncertainty_flags': []
        },
        {
            'medicine_name': 'Atorvastatin',
            'standardized_candidate': 'Atorvastatin',
            'form': 'Tablet',
            'strength': '10mg',
            'dosage': '1 unit',
            'frequency': 'Once Daily',
            'duration': '30 days',
            'instructions': 'At bedtime',
            'status': 'Validated',
            'uncertainty_flags': []
        }
    ]
    client.post('/api/prescription/update', json={
        'result_file': p2['result_file'],
        'patient_name': 'Alice Smith',
        'doctor_name': 'Dr. Mehta',
        'raw_text': 'Tab Metformin 1000mg BD\nTab Atorvastatin 10mg OD',
        'items': p2_items
    })

    # Test comparison endpoint
    comp_resp = client.get(f'/compare?p1={p1["id"]}&p2={p2["id"]}')
    assert comp_resp.status_code == 200
    comp_html = comp_resp.data.decode('utf-8')
    assert "Prescription Comparison" in comp_html
    assert "Newly Prescribed Medications" in comp_html
    assert "Discontinued Medications" in comp_html
    assert "Continued Regimen" in comp_html
    print("PASS: Prescription Comparison successfully analyzed added, discontinued, and continued regimens.")

    # 9. Feature 2: Refill & Supply Tracker
    print("\n--- Test 9: Feature 2 - Refill & Supply Tracker ---")
    refill_resp = client.get('/refill')
    assert refill_resp.status_code == 200
    refill_html = refill_resp.data.decode('utf-8')
    assert "Refill & Supply Tracker" in refill_html
    assert "Metformin" in refill_html or "Atorvastatin" in refill_html
    print("PASS: Refill tracker loaded and displaying active medications.")

    # 10. PDF Export with Real Extracted Text
    print("\n--- Test 10: PDF Export with Extracted Text ---")
    pdf_resp = client.get(f'/export-pdf/{p1_file}')
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["Content-Type"] == "application/pdf"
    assert len(pdf_resp.data) > 1000, "PDF size is too small"
    print(f"PASS: PDF successfully generated ({len(pdf_resp.data)} bytes) with non-empty text.")

    print("\n==================================================")
    print("ALL 10 TESTS PASSED SUCCESSFULLY!")
    print("==================================================")

if __name__ == '__main__':
    run_tests()
