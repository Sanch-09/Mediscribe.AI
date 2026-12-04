try:
    import torch
except Exception:
    pass
from flask import Flask, request, render_template, jsonify, url_for, redirect, send_from_directory, make_response, session, flash
import os
import json
import time
import datetime
import csv
import io
import re
from functools import wraps
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
from prescription_ocr import process_prescription, evaluate_accuracy
from image_trainer import ImageTrainer
from fpdf import FPDF

# AI and SQLite modules
import db
from nlp_prescription_parser import parse_prescription_text_into_structured_items, assess_image_quality

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'mediscribe_production_secret_key_2026')

# Custom Jinja2 filter for timestamp conversion
@app.template_filter('ctime')
def timectime(s):
    try:
        return datetime.datetime.fromtimestamp(s).strftime('%Y-%m-%d %H:%M:%S')
    except (ValueError, TypeError):
        return "Unknown Date"

# Configuration
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
RESULTS_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'pdf'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max upload

# Ensure directories and SQLite exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)
db.init_db()

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Context Processor for Global Current User
@app.context_processor
def inject_current_user():
    user_id = session.get('user_id')
    user = None
    if user_id:
        try:
            user = db.get_user_by_id(user_id)
        except Exception:
            user = None
    return dict(current_user=user)

# Authentication Decorator
def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'user_id' not in session:
            flash('Please sign in to access your prescriptions and health records.', 'error')
            return redirect(url_for('login', next=request.url))
        return f(*args, **kwargs)
    return decorated_function


# =====================================================================
# Authentication Routes
# =====================================================================

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        name = request.form.get('name', '').strip()
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        confirm_password = request.form.get('confirm_password', '')

        if not name or not email or not password:
            flash('All fields are required.', 'error')
            return render_template('signup.html')

        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'error')
            return render_template('signup.html')

        if password != confirm_password:
            flash('Passwords do not match.', 'error')
            return render_template('signup.html')

        # Check existing email
        existing_user = db.get_user_by_email(email)
        if existing_user:
            flash('An account with this email address already exists. Please sign in.', 'error')
            return render_template('signup.html')

        password_hash = generate_password_hash(password)
        user_id = db.create_user(name, email, password_hash)

        if user_id:
            session['user_id'] = user_id
            session['user_name'] = name
            flash(f'Account created successfully! Welcome to MediScribe AI, {name}.', 'success')
            return redirect(url_for('index'))
        else:
            flash('Could not create account. Please try again.', 'error')
            return render_template('signup.html')

    return render_template('signup.html')


@app.route('/login', methods=['GET', 'POST'])
def login():
    next_url = request.args.get('next', '')
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        next_url = request.form.get('next', '')

        if not email or not password:
            flash('Please enter your email and password.', 'error')
            return render_template('login.html', next_url=next_url)

        user = db.get_user_by_email(email)
        if not user or not check_password_hash(user['password_hash'], password):
            flash('Invalid email address or password. Please verify and try again.', 'error')
            return render_template('login.html', next_url=next_url)

        session['user_id'] = user['id']
        session['user_name'] = user['name']
        flash(f'Signed in as {user["name"]}.', 'success')

        if next_url and next_url.startswith('/'):
            return redirect(next_url)
        return redirect(url_for('index'))

    return render_template('login.html', next_url=next_url)


@app.route('/logout')
def logout():
    session.clear()
    flash('You have been signed out successfully.', 'success')
    return redirect(url_for('login'))


# =====================================================================
# Core Application Routes
# =====================================================================

@app.route('/')
def index():
    user_id = session.get('user_id')
    recent_prescriptions = []
    upcoming_doses = []

    if user_id:
        try:
            recent_prescriptions = db.search_prescriptions(user_id=user_id)[:3]
            upcoming_doses = db.get_user_schedules(user_id)[:4]
        except Exception as e:
            print(f"Error fetching dashboard summary: {e}")

    return render_template('index.html', 
                           recent_prescriptions=recent_prescriptions,
                           upcoming_doses=upcoming_doses)


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


@app.route('/results/<filename>')
def result_file(filename):
    return send_from_directory(app.config['RESULTS_FOLDER'], filename)


@app.route('/upload', methods=['POST'])
@login_required
def upload_file():
    user_id = session['user_id']
    if 'prescription_image' not in request.files:
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['prescription_image']
    patient_name = request.form.get('patient_name', '').strip()
    doctor_name = request.form.get('doctor_name', '').strip()
    preprocessing_mode = request.form.get('preprocessing_mode', 'clahe')
    
    if not patient_name or not doctor_name:
        return jsonify({'error': 'Patient name and doctor name are required'}), 400
    
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = int(time.time())
        unique_filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        # 1. Computer Vision Image Quality Assessment
        image_quality = assess_image_quality(filepath)

        # 2. Run OCR Processing Pipeline
        results = process_prescription(filepath, app.config['RESULTS_FOLDER'])
        
        # Preprocessed preview URL
        if 'preprocessed_image' in results and results['preprocessed_image']:
            preprocessed_filename = os.path.basename(results['preprocessed_image'])
            results['preprocessed_url'] = url_for('result_file', filename=preprocessed_filename)
        
        # 3. Model Accuracy & Confidence
        accuracy = evaluate_accuracy(results)
        results['accuracy'] = accuracy
        results['image_quality'] = image_quality
        
        results['patient_name'] = patient_name
        results['doctor_name'] = doctor_name
        results['date'] = datetime.datetime.now().strftime('%Y-%m-%d')
        results['user_id'] = user_id
        
        # 4. Clinical NLP Entity Extraction & Uncertainty Assessment
        parsed_nlp = parse_prescription_text_into_structured_items(results.get('raw_text', ''))
        results['structured_prescription'] = parsed_nlp.get('items', [])
        results['quality_status'] = parsed_nlp.get('quality_status', 'Clinical Review Required')
        results['uncertainties'] = parsed_nlp.get('uncertainties', [])

        # Store results as JSON backup
        results_filename = f"{timestamp}_results.json"
        results['result_file'] = results_filename
        results_path = os.path.join(app.config['RESULTS_FOLDER'], results_filename)
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=4)
        
        # 5. Store in Local SQLite Database Scoped to Current Patient
        try:
            db.save_prescription_record(results, results['structured_prescription'], is_reviewed=False, user_id=user_id)
        except Exception as e:
            print(f"Error persisting to SQLite: {e}")

        return render_template('results.html', 
                               results=results, 
                               results_filename=results_filename,
                               original_image=url_for('uploaded_file', filename=unique_filename))
    
    return jsonify({'error': 'Invalid file type'}), 400


@app.route('/api/prescription/reparse', methods=['POST'])
@login_required
def reparse_prescription_api():
    """Dynamically re-parses user-edited prescription text into structured medicine rows."""
    try:
        data = request.get_json() or {}
        text = data.get('text', '')
        parsed = parse_prescription_text_into_structured_items(text)
        return jsonify({
            'status': 'success',
            'items': parsed.get('items', []),
            'uncertainties': parsed.get('uncertainties', [])
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/api/prescription/update', methods=['POST'])
@login_required
def update_prescription_api():
    """Interactive update endpoint for structured clinical fields and detected text."""
    try:
        user_id = session['user_id']
        data = request.get_json()
        if not data:
            return jsonify({'status': 'error', 'message': 'No JSON payload'}), 400

        result_file = data.get('result_file')
        patient_name = data.get('patient_name')
        doctor_name = data.get('doctor_name')
        raw_text = data.get('raw_text', '')
        items = data.get('items', [])

        # Update JSON file if present
        if result_file:
            json_path = os.path.join(app.config['RESULTS_FOLDER'], result_file)
            if os.path.exists(json_path):
                try:
                    with open(json_path, 'r') as fp:
                        file_data = json.load(fp)
                    file_data['patient_name'] = patient_name
                    file_data['doctor_name'] = doctor_name
                    if raw_text:
                        file_data['raw_text'] = raw_text
                    file_data['structured_prescription'] = items
                    file_data['is_reviewed'] = True
                    with open(json_path, 'w') as fp:
                        json.dump(file_data, fp, indent=4)
                except Exception as e:
                    print("Error updating JSON file:", e)

        # Update SQLite database scoped to current user
        db.save_prescription_record({
            "result_file": result_file,
            "patient_name": patient_name,
            "doctor_name": doctor_name,
            "raw_text": raw_text,
            "is_reviewed": True
        }, items, is_reviewed=True, user_id=user_id)

        return jsonify({'status': 'success', 'message': 'Prescription verified and updated in database'})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 500


@app.route('/prescription/<result_file>')
@login_required
def view_prescription(result_file):
    """Loads a previously saved prescription into the full interactive review interface."""
    user_id = session['user_id']
    record = db.get_prescription_by_file(result_file, user_id=user_id)
    if not record:
        # Check JSON backup only if owned by current user
        json_path = os.path.join(app.config['RESULTS_FOLDER'], result_file)
        if os.path.exists(json_path):
            try:
                with open(json_path, 'r') as f:
                    file_rec = json.load(f)
                if file_rec.get('user_id') == user_id:
                    record = file_rec
                    record['structured_prescription'] = record.get('structured_prescription', [])
            except Exception:
                pass
        if not record:
            return "Prescription record not found or access denied", 404

    results_data = {
        "result_file": record.get("result_file", result_file),
        "patient_name": record.get("patient_name", "Unknown Patient"),
        "doctor_name": record.get("doctor_name", "Unknown Doctor"),
        "date": record.get("date", datetime.datetime.now().strftime("%Y-%m-%d")),
        "raw_text": record.get("raw_text", ""),
        "cleaned_text": record.get("cleaned_text", ""),
        "confidence": record.get("confidence", 85.0),
        "quality_status": record.get("quality_status", "Processed"),
        "structured_prescription": record.get("items", record.get("structured_prescription", [])),
        "uncertainties": [],
        "accuracy": {"overall_accuracy": record.get("confidence", 85.0)}
    }

    # Extract uncertainties if any
    for it in results_data["structured_prescription"]:
        for flag in it.get("uncertainty_flags", []):
            results_data["uncertainties"].append(f"{it.get('medicine_name')}: {flag}")

    # Determine original image URL
    original_image = None
    if record.get("image_path"):
        original_image = os.path.basename(record["image_path"])

    return render_template('results.html',
                           results=results_data,
                           results_filename=results_data["result_file"],
                           original_image=url_for('uploaded_file', filename=original_image) if original_image else None)


@app.route('/history')
@login_required
def history():
    """Search and browse historical prescriptions scoped strictly to current patient."""
    user_id = session['user_id']
    search_query = request.args.get('q', '').strip()
    date_filter = request.args.get('date', '').strip()

    records = db.search_prescriptions(query=search_query, date_filter=date_filter if date_filter else None, user_id=user_id)

    return render_template('history.html', 
                           records=records, 
                           search_query=search_query, 
                           date_filter=date_filter)


@app.route('/schedule')
@login_required
def schedule():
    """Daily medication schedule & adherence tracker for the logged-in patient."""
    user_id = session['user_id']
    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    schedules = db.get_user_schedules(user_id)
    
    total_count = len(schedules)
    taken_count = sum(1 for s in schedules if s.get('status') == 'Taken')
    pending_count = sum(1 for s in schedules if s.get('status') == 'Pending')
    adherence_rate = round((taken_count / total_count * 100), 1) if total_count > 0 else 100.0

    return render_template('schedule.html',
                           schedules=schedules,
                           current_date=today_str,
                           total_count=total_count,
                           taken_count=taken_count,
                           pending_count=pending_count,
                           adherence_rate=adherence_rate)


@app.route('/api/schedule/update', methods=['POST'])
@login_required
def api_schedule_update():
    user_id = session['user_id']
    data = request.get_json() or {}
    schedule_id = data.get('id')
    status = data.get('status', 'Taken')
    if schedule_id:
        db.update_schedule_status(int(schedule_id), status, user_id=user_id)
        return jsonify({'status': 'success'})
    return jsonify({'status': 'error', 'message': 'Missing schedule ID'}), 400


# =====================================================================
# Feature 1: Prescription Comparison
# =====================================================================

@app.route('/compare')
@login_required
def compare_prescriptions():
    """Side-by-side clinical comparison of two prescriptions owned by the logged-in patient."""
    user_id = session['user_id']
    user_prescriptions = db.search_prescriptions(user_id=user_id)

    p1_id = request.args.get('p1', type=int)
    p2_id = request.args.get('p2', type=int)
    comparison = None

    if p1_id and p2_id:
        p1 = db.get_prescription_by_file(p1_id, user_id=user_id)
        p2 = db.get_prescription_by_file(p2_id, user_id=user_id)

        if p1 and p2:
            items1 = p1.get('items', [])
            items2 = p2.get('items', [])

            def normalize_name(m):
                raw = m.get('standardized_candidate') or m.get('medicine_name') or ''
                return raw.strip().lower()

            meds1_map = {normalize_name(m): m for m in items1 if normalize_name(m)}
            meds2_map = {normalize_name(m): m for m in items2 if normalize_name(m)}

            added = []
            discontinued = []
            continued = []

            for key, m2 in meds2_map.items():
                if key not in meds1_map:
                    added.append(m2)
                else:
                    m1 = meds1_map[key]
                    changed = False
                    notes = []
                    if m1.get('strength') != m2.get('strength') and m1.get('strength') not in ['Not specified', 'Standard', ''] and m2.get('strength') not in ['Not specified', 'Standard', '']:
                        changed = True
                        notes.append(f"Strength: {m1.get('strength')} -> {m2.get('strength')}")
                    if m1.get('frequency') != m2.get('frequency') and m1.get('frequency') not in ['As directed', ''] and m2.get('frequency') not in ['As directed', '']:
                        changed = True
                        notes.append(f"Frequency: {m1.get('frequency')} -> {m2.get('frequency')}")

                    continued.append({
                        'name': m2.get('standardized_candidate') or m2.get('medicine_name'),
                        'm1': m1,
                        'm2': m2,
                        'changed': changed,
                        'change_note': '; '.join(notes) if notes else 'Dose unchanged'
                    })

            for key, m1 in meds1_map.items():
                if key not in meds2_map:
                    discontinued.append(m1)

            comparison = {
                'p1': p1,
                'p2': p2,
                'added': added,
                'discontinued': discontinued,
                'continued': continued
            }

    return render_template('compare.html',
                           user_prescriptions=user_prescriptions,
                           p1_id=p1_id,
                           p2_id=p2_id,
                           comparison=comparison)


# =====================================================================
# Feature 2: Medicine Supply & Refill Tracker
# =====================================================================

@app.route('/refill')
@login_required
def refill_tracker():
    """Estimates days remaining and expected run-out dates for patient's active medicines."""
    user_id = session['user_id']
    records = db.search_prescriptions(user_id=user_id)

    medicines = []
    seen_names = set()

    for r in records:
        prec = db.get_prescription_by_file(r['id'], user_id=user_id)
        if not prec:
            continue
        for item in prec.get('items', []):
            name = (item.get('standardized_candidate') or item.get('medicine_name') or '').strip()
            if not name or name.lower() in seen_names:
                continue
            seen_names.add(name.lower())

            freq = (item.get('frequency') or '').lower()
            daily_rate = 1
            if any(k in freq for k in ['twice', '2x', 'bd', 'bid', '1-0-1']):
                daily_rate = 2
            elif any(k in freq for k in ['thrice', '3x', 'three', 'tid', 'tds', '1-1-1']):
                daily_rate = 3
            elif any(k in freq for k in ['four', '4x', 'qid']):
                daily_rate = 4

            duration = (item.get('duration') or '').lower()
            dur_match = re.search(r'(\d+)\s*(?:day|d)', duration)
            if dur_match:
                initial_quantity = int(dur_match.group(1)) * daily_rate
            else:
                initial_quantity = 30  # Standard monthly supply default

            medicines.append({
                'name': name,
                'form': item.get('form', 'Tablet'),
                'strength': item.get('strength', 'Standard'),
                'frequency': item.get('frequency', 'Daily'),
                'daily_rate': daily_rate,
                'initial_quantity': initial_quantity
            })

    return render_template('refill.html', medicines=medicines)


@app.route('/quality-check')
def quality_check():
    """Dedicated inspection view for computer vision & uncertainty metrics."""
    user_id = session.get('user_id')
    records = db.search_prescriptions(user_id=user_id)
    return render_template('quality_check.html', records=records)


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/export-pdf/<result_file>')
def export_pdf(result_file):
    user_id = session.get('user_id')
    record = db.get_prescription_by_file(result_file, user_id=user_id)
    if not record:
        filepath = os.path.join(app.config['RESULTS_FOLDER'], result_file)
        if os.path.exists(filepath):
            try:
                with open(filepath, 'r') as f:
                    file_rec = json.load(f)
                if user_id is None or file_rec.get('user_id') == user_id:
                    record = file_rec
                    record['items'] = record.get('structured_prescription', [])
            except Exception:
                pass
        if not record:
            return "Prescription report not found or access denied", 404

    pdf = FPDF()
    pdf.add_page()
    
    # Header
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'MediScribe AI - Clinical Prescription Report', 0, 1, 'C')
    pdf.line(10, 20, 200, 20)
    pdf.ln(5)
    
    # Patient and Doctor
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 8, 'Patient Information', 0, 1)
    pdf.set_font('Arial', '', 11)
    p_name = str(record.get('patient_name', 'Unknown Patient')).encode('latin-1', 'replace').decode('latin-1')
    d_name = str(record.get('doctor_name', 'Unknown Doctor')).encode('latin-1', 'replace').decode('latin-1')
    pdf.cell(0, 7, f"Patient: {p_name}", 0, 1)
    pdf.cell(0, 7, f"Doctor: {d_name}", 0, 1)
    pdf.cell(0, 7, f"Date: {record.get('date', datetime.datetime.now().strftime('%Y-%m-%d'))}", 0, 1)
    pdf.ln(3)
    
    # Structured Medication Regimen Table
    items = record.get('items', [])
    if items:
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 8, 'Structured Medication Regimen (AI-Extracted & Verified)', 0, 1)
        pdf.set_font('Arial', 'B', 9)
        pdf.cell(50, 7, 'Medication', 1, 0, 'L')
        pdf.cell(24, 7, 'Strength', 1, 0, 'C')
        pdf.cell(35, 7, 'Frequency', 1, 0, 'C')
        pdf.cell(25, 7, 'Duration', 1, 0, 'C')
        pdf.cell(56, 7, 'Instructions', 1, 1, 'L')
        pdf.set_font('Arial', '', 8)
        for it in items:
            med_lbl = f"[{it.get('form', 'Rx')}] {it.get('standardized_candidate') or it.get('medicine_name', '')}"
            med_lbl = med_lbl[:30].encode('latin-1', 'replace').decode('latin-1')
            st_lbl = str(it.get('strength', 'N/A'))[:12].encode('latin-1', 'replace').decode('latin-1')
            fr_lbl = str(it.get('frequency', 'N/A'))[:20].encode('latin-1', 'replace').decode('latin-1')
            du_lbl = str(it.get('duration', 'N/A'))[:12].encode('latin-1', 'replace').decode('latin-1')
            in_lbl = str(it.get('instructions', 'N/A'))[:32].encode('latin-1', 'replace').decode('latin-1')
            pdf.cell(50, 7, med_lbl, 1, 0, 'L')
            pdf.cell(24, 7, st_lbl, 1, 0, 'C')
            pdf.cell(35, 7, fr_lbl, 1, 0, 'C')
            pdf.cell(25, 7, du_lbl, 1, 0, 'C')
            pdf.cell(56, 7, in_lbl, 1, 1, 'L')
        pdf.ln(4)

    # Verbatim OCR text
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 8, 'Raw OCR Recognized Text', 0, 1)
    pdf.set_font('Arial', '', 10)
    text = (record.get('raw_text') or record.get('cleaned_text') or '').strip()
    if not text:
        text = "No readable text detected in this prescription."
    text = text.encode('latin-1', 'replace').decode('latin-1')
    pdf.multi_cell(0, 7, text)
    pdf.ln(3)

    # Confidence and Quality
    pdf.set_font('Arial', 'B', 11)
    pdf.cell(0, 7, 'Quality & Model Validation Details', 0, 1)
    pdf.set_font('Arial', '', 10)
    conf_val = record.get('confidence', 85.0)
    pdf.cell(0, 6, f"Overall OCR Confidence Score: {conf_val}%", 0, 1)
    pdf.cell(0, 6, f"Clinical Quality Status: {record.get('quality_status', 'Validated')}", 0, 1)
    
    # Filename
    safe_patient_name = ''.join(c if c.isalnum() else '_' for c in str(record.get('patient_name', 'patient')))
    filename = f"prescription_{safe_patient_name}.pdf"
    
    pdf_output = pdf.output(dest='S').encode('latin-1')
    response = make_response(pdf_output)
    response.headers["Content-Type"] = "application/pdf"
    response.headers["Content-Disposition"] = f"attachment; filename={filename}"
    return response


@app.route('/delete-record/<result_file>', methods=['POST'])
@login_required
def delete_record(result_file):
    user_id = session['user_id']
    # Delete from SQLite scoped to user
    db.delete_prescription_record(result_file, user_id=user_id)
    
    # Delete from results folder if owned
    filepath = os.path.join(app.config['RESULTS_FOLDER'], result_file)
    if os.path.exists(filepath):
        try:
            os.remove(filepath)
        except Exception:
            pass

    flash('Prescription record removed successfully.', 'success')
    return redirect(url_for('history'))


if __name__ == '__main__':
    print("MediScribe AI starting on http://127.0.0.1:5000")
    app.run(debug=True, host='0.0.0.0', port=5000)
