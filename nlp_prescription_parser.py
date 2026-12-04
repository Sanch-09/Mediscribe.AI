import re
import cv2
import numpy as np
import spacy
from fuzzywuzzy import fuzz, process

try:
    nlp = spacy.load("en_core_web_sm")
except Exception:
    nlp = None

# Comprehensive clinical dictionary of medications (focused on Indian, dental, and general practice)
MEDICATION_KNOWLEDGE_BASE = {
    "Augmentin (Amoxicillin + Clavulanic Acid)": [
        "augmentin", "auqmentn", "auqmentin", "augmentn", "moxclav", "clavam", "amoxyclav", "amoxclav"
    ],
    "Enzoflam (Diclofenac + Paracetamol + Serratiopeptidase)": [
        "enzoflam", "enzflan", "enzoflan", "enzflam", "seren", "flanzen"
    ],
    "Hexigel (Chlorhexidine Gluconate Gum Paint)": [
        "hexigel", "hexigel gum paint", "hexigel gum pant", "hexigel pant", "chlorhexidine", "hexidine", "rexidin"
    ],
    "Paracetamol": [
        "paracetamol", "crocin", "dolo", "calpol", "pacimol", "panadol", "acetaminophen", "metacin", "sumo"
    ],
    "Amoxicillin": [
        "amoxicillin", "amox", "amoxil", "novamox", "mox", "almoxi"
    ],
    "Ibuprofen": [
        "ibuprofen", "brufen", "combiflam", "ibugesic", "advil", "motrin"
    ],
    "Aceclofenac": [
        "aceclofenac", "zerodol", "hifenac", "aceclo", "movon"
    ],
    "Diclofenac": [
        "diclofenac", "voveran", "voltaren", "diclomax", "reactin"
    ],
    "Pantoprazole": [
        "pantoprazole", "pantocid", "pan", "pantodac", "pan-d", "pantop"
    ],
    "Omeprazole": [
        "omeprazole", "omez", "ocid", "prilosec", "losec"
    ],
    "Rabeprazole": [
        "rabeprazole", "razo", "rablet", "rabicip", "rabemac"
    ],
    "Azithromycin": [
        "azithromycin", "azee", "azithral", "zithromax", "aziwok", "azimax"
    ],
    "Cefixime": [
        "cefixime", "taxim-o", "suprax", "mahacef", "cefi"
    ],
    "Ofloxacin": [
        "ofloxacin", "zenflox", "oflin", "oflox", "tarivid"
    ],
    "Metronidazole": [
        "metronidazole", "flagyl", "metrogyl", "metro"
    ],
    "Cetirizine": [
        "cetirizine", "cetzine", "alerid", "zyrtec", "cetcip"
    ],
    "Levocetirizine": [
        "levocetirizine", "levocet", "teczine", "xyzal", "vozcet"
    ],
    "Montelukast": [
        "montelukast", "singulair", "montair", "montek", "monticope"
    ],
    "Metformin": [
        "metformin", "glycomet", "glucophage", "gluformin", "glyciphage"
    ],
    "Atorvastatin": [
        "atorvastatin", "atorva", "lipitor", "atocor", "storvas"
    ],
    # Enhanced medication knowledge base
    "Amlodipine": ["amlodipine", "amlo", "amlokind", "norvasc", "amlopress", "hanlo", "stamlo"],
    "Atorvastatin": ["atorvastatin", "atorva", "lipitor", "atocor", "storvas", "aat", "atorlip"],
    "Telmisartan": ["telmisartan", "telma", "telsar", "telvas", "cresar"],
    "Losartan": ["losartan", "cozaar", "losar", "repace", "zaart"],
    "Metformin": ["metformin", "glycomet", "glucophage", "gluformin", "glyciphage"],
    "Dytor (Torsemide)": ["dytor", "dial", "torsemide", "tide"],
    "Pan (Pantoprazole)": ["pantoprazole", "pantocid", "pan", "pantodac", "pan-d", "pantop"],
    "Zifi (Cefixime)": ["cefixime", "zifi", "taxim-o", "suprax", "mahacef", "cefi"],
    "Dolo 650 (Paracetamol)": ["dolo", "dolo 650", "paracetamol", "calpol", "crocin", "pacimol"],
    "Combiflam (Ibuprofen + Paracetamol)": ["combiflam", "brufen", "ibuprofen", "ibugesic"],
    "Zerodol (Aceclofenac)": ["zerodol", "aceclofenac", "hifenac", "aceclo"],
    "Voveran (Diclofenac)": ["voveran", "diclofenac", "voltaren", "diclomax"],
    "Azithral (Azithromycin)": ["azithral", "azithromycin", "azee", "zithromax", "aziwok"],
    "Cipcal / Shelcal (Calcium + Vit D3)": ["shelcal", "cipcal", "calcium", "gemcal"],
    "Becosules (Vitamin B Complex)": ["becosules", "b-complex", "neurobion", "polybion"],
    "Supradyn / Multivitamin": ["supradyn", "zincovit", "a to z", "multivitamin"],
    "Betadine (Povidone Iodine)": ["betadine", "povidone", "povisept", "wockadine"],
    "Kenacort (Triamcinolone)": ["kenacort", "triamcinolone", "oracort", "tess"],
    "Ketorolac": ["ketorolac", "ketorol", "ketoflam", "toradol"],
    "Tramadol": ["tramadol", "ultram", "tramazac", "tramacip"]
}

FORM_PATTERNS = [
    (r'\b(?:gel|gum paint|gum pant|pant|paint|ointment|oint|cream|lotion)\b\.?', "Gel / Topical"),
    (r'\b(?:tab(?:let)?s?|ra\.|tb\.|t\.)\b\.?', "Tablet"),
    (r'\b(?:cap(?:sule)?s?|cp\.)\b\.?', "Capsule"),
    (r'\b(?:syp|syrup)\b\.?', "Syrup"),
    (r'\b(?:inj(?:ection)?)\b\.?', "Injection"),
    (r'\b(?:drop(?:s)?)\b\.?', "Drops"),
    (r'\b(?:susp(?:ension)?)\b\.?', "Suspension"),
    (r'\b(?:inhaler|puff)\b\.?', "Inhaler"),
    (r'\b(?:mouthwash|gargle)\b\.?', "Mouthwash / Gargle"),
]

STRENGTH_PATTERNS = [
    r'(\d+(?:\.\d+)?)\s*(?:mg|g|gm|mcg|ml|%|iu)\b',
    r'(\d+)\s*(?:smy|smp|sm)',              # OCR error for mg (e.g. 5smy -> 5mg, 62sm -> 625mg)
    r'smy\b|smp\b',                         # 5mg OCR shorthand
    r'pos\s*my',                            # OCR error for 500mg
]

FREQUENCY_PATTERNS = [
    (r'\b(?:1-0-1|1-1-1|1-0-0|0-0-1|0-1-0|0-1-1|1-1-0)\b', "Explicit Dose Matrix"),
    (r'\b(?:once\s+daily|once\s+a\s+day|1\s+time\s+a\s+day|1x\s*daily|1\s*x\s*day|-?1x\d*\w*|1x|ody|o\.d\.|od)\b', "Once Daily (OD)"),
    (r'\b(?:twice\s+daily|twice\s+a\s+day|2\s+times\s+a\s+day|2x\s*daily|bid|b\.i\.d\.|bd|b\.d\.)\b', "Twice Daily (BD)"),
    (r'\b(?:thrice\s+daily|three\s+times\s+a\s+day|3\s+times\s+a\s+day|tid|t\.i\.d\.|tds|t\.d\.s\.)\b', "Three Times Daily (TID)"),
    (r'\b(?:four\s+times\s+daily|4\s+times\s+a\s+day|qid|q\.i\.d\.)\b', "Four Times Daily (QID)"),
    (r'\b(?:every\s+\d+\s+hours?|q\d+h)\b', "Interval Dose"),
    (r'\b(?:at\s+bedtime|bedtime|night|qhs|hs|noct)\b', "At Bedtime (HS)"),
    (r'\b(?:as\s+needed|when\s+required|sos|prn)\b', "As Needed (SOS)"),
]

DURATION_PATTERNS = [
    r'\b(?:for\s*)?(\d+)\s*(days?|d|day)\b',
    r'\b(?:for\s*)?(\d+)\s*(weeks?|wk|w)\b',
    r'\b(?:for\s*)?(\d+)\s*(months?|mo)\b',
    r'-?1x(\d+)\s*(days?|week|weeks?)',
    r'(\d+)\s*oday\b',                       # OCR error e.g. 3oday -> 30 days
]

INSTRUCTION_PATTERNS = [
    (r'\b(?:afle|after|aftr|pc|p\.c\.)\s*(?:meals?|food|breakfast|dinner|lunch)\b', "After meals"),
    (r'\b(?:befoce|before|befor|ac|a\.c\.)\s*(?:meals?|food|breakfast|dinner|lunch)\b', "Before meals"),
    (r'\b(?:with\s+food|along\s+with\s+meals?)\b', "With food"),
    (r'\b(?:empty\s+stomach)\b', "On an empty stomach"),
    (r'\b(?:massage|apply|apply\s+gently|rinse|gargle)\b', "Apply / Massage as directed"),
    (r'\b(?:with\s+warm\s+water|with\s+plenty\s+of\s+water)\b', "With water"),
]


def assess_image_quality(image_path):
    """
    Evaluates image quality metrics using OpenCV:
    - Laplacian variance for sharpness/blur detection
    - Brightness and contrast assessment
    """
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"status": "error", "message": "Could not read image"}

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Blur check via Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        blur_status = "Sharp" if laplacian_var > 100 else ("Moderate" if laplacian_var > 40 else "Blurry")

        # Brightness & contrast
        mean_brightness = float(np.mean(gray))
        contrast = float(np.std(gray))

        quality_score = min(100.0, max(10.0, (laplacian_var / 3.0) + (contrast * 0.6)))
        
        return {
            "status": "success",
            "sharpness_score": round(laplacian_var, 1),
            "sharpness_label": blur_status,
            "mean_brightness": round(mean_brightness, 1),
            "contrast_score": round(contrast, 1),
            "overall_quality_score": round(quality_score, 1),
            "resolution": f"{img.shape[1]}x{img.shape[0]}"
        }
    except Exception as e:
        return {"status": "error", "message": str(e)}


def match_medication_candidate(text):
    """
    Fuzzy-matches medication candidates against the clinical database.
    Returns: (best_match_name, score, is_matched)
    """
    cleaned = re.sub(r'^(?:tab|cap|syp|inj|adv|rx|dr)\.?\s*', '', text, flags=re.IGNORECASE).strip()
    cleaned = re.sub(r'\s*\d+.*$', '', cleaned).strip() # remove dosage suffix
    
    if len(cleaned) < 3:
        return None, 0, False

    best_match = None
    best_score = 0

    cleaned_lower = cleaned.lower()

    for canonical_name, aliases in MEDICATION_KNOWLEDGE_BASE.items():
        # Check canonical
        score = fuzz.partial_ratio(cleaned_lower, canonical_name.lower())
        if score > best_score:
            best_score = score
            best_match = canonical_name

        # Check aliases
        for alias in aliases:
            ratio = fuzz.ratio(cleaned_lower, alias.lower())
            pratio = fuzz.partial_ratio(cleaned_lower, alias.lower())
            max_s = max(ratio, pratio)
            if max_s > best_score:
                best_score = max_s
                best_match = canonical_name

    if best_score >= 68:
        return best_match, best_score, True
    return None, best_score, False


def parse_prescription_text_into_structured_items(raw_text, line_details=None):
    """
    Main AI & NLP Parsing Pipeline:
    1. Line-level segmentation and token classification.
    2. Candidate prescription item grouping.
    3. Entity recognition for Form, Medicine, Strength, Frequency, Duration, Instructions.
    4. Fuzzy knowledge-base candidate verification.
    5. Uncertainty & confidence tagging for clinical review.
    """
    if not raw_text or not raw_text.strip():
        return {
            "items": [],
            "overall_confidence": 0.0,
            "quality_status": "No readable text detected",
            "uncertainties": ["The OCR engine could not recognize any characters from this image."],
            "metadata": {}
        }

    raw_lines = [l.strip() for l in raw_text.splitlines() if l.strip()]
    
    # Store confidence mapping if available
    line_conf_map = {}
    if line_details:
        for idx, item in enumerate(line_details):
            if isinstance(item, dict):
                line_conf_map[item.get("text", "").strip()] = item.get("confidence", 0.85)

    # 1. Filter out clinic headers and patient metadata lines
    clinical_lines = []
    metadata = {"patient_name": None, "doctor_name": None, "date": None}
    
    date_regex = re.compile(r'\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4})\b')
    patient_regex = re.compile(r'\b(?:mr|mrs|ms|dr|master)\.?\s*([a-zA-Z\s]+)', re.IGNORECASE)

    for line in raw_lines:
        lower = line.lower()
        
        # Check Date
        date_match = date_regex.search(line)
        if date_match and not metadata["date"]:
            metadata["date"] = date_match.group(0)

        # Check Patient
        pat_match = patient_regex.search(line)
        if pat_match and not metadata["patient_name"]:
            if not any(k in lower for k in ["clinic", "hospital", "dental", "ph:", "web:"]):
                metadata["patient_name"] = pat_match.group(0).strip()

        # Skip clinic headers, contact info, and generic exam headers
        if any(h in lower for h in [
            "clinic", "hospital", "dental", "dr.", "mbbs", "bds", "regd no", "reg no",
            "phone", "mophone", "tel:", "address", "smile designing", "teeth whitening",
            "ph:", "email:", "web:", "age/gender", "name:", "date:"
        ]) and not any(m in lower for m in ["tab", "cap", "mg", "smy", "1-0", "od", "bd"]):
            if "dr." in lower and not metadata["doctor_name"]:
                metadata["doctor_name"] = line
            continue
        
        # Skip isolated date or demographic headers
        if re.match(r'^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$', line) or re.match(r'^(?:age|gender|phone|address|date|name)[:\s-]*$', line, re.IGNORECASE):
            continue

        if line in ["R", "Rx", "R/", "PR", "BR-", "ECG", "CUE"]:
            continue

        clinical_lines.append(line)

    # 2. Identify candidate medication lines vs modifier lines
    # A candidate line has a drug name, form, strength, frequency, or is in the clinical body
    def is_medication_line(text):
        t_low = text.lower()
        if re.search(r'\b(?:tab|cap|syp|inj|adv|rx|drops?|gel|paint|ointment|ra\.|tb\.)\b', t_low):
            return True
        if re.search(r'\b\d+\s*(?:mg|gm|mcg|ml|smy|smp|%)\b|\bpos\s*my\b', t_low):
            return True
        if re.search(r'\b(?:1-0-1|1-1-1|1-0-0|0-0-1|0-1-0|0-1-1|1-1-0|ody|od|bd|tid|qid|daily|hs|sos)\b', t_low):
            return True
        # Check dictionary
        for med_name, aliases in MEDICATION_KNOWLEDGE_BASE.items():
            if fuzz.partial_ratio(t_low, med_name.lower()) > 75:
                return True
            for a in aliases:
                if a in t_low:
                    return True
        return False

    def is_modifier_line(text):
        t_low = text.lower()
        return bool(re.search(r'\b(?:meals?|food|breakfast|dinner|lunch|massage|apply|water|days?|weeks?|night)\b', t_low))

    grouped_entries = []
    current_entry = []

    for line in clinical_lines:
        # If it's a modifier line following an existing entry, attach it
        if current_entry and is_modifier_line(line) and not is_medication_line(line):
            current_entry.append(line)
        elif is_medication_line(line):
            if current_entry:
                grouped_entries.append(" | ".join(current_entry))
            current_entry = [line]
        else:
            # If line has reasonable length and letters, treat as candidate if we don't have one
            if len(line) >= 3 and re.search(r'[a-zA-Z]{3,}', line):
                if current_entry and not is_medication_line(current_entry[0]):
                    current_entry.append(line)
                else:
                    if current_entry:
                        grouped_entries.append(" | ".join(current_entry))
                    current_entry = [line]

    if current_entry:
        grouped_entries.append(" | ".join(current_entry))

    # If no grouping triggered, fall back to any clinical lines with alphanumeric content
    if not grouped_entries:
        grouped_entries = [l for l in clinical_lines if len(l) > 2 and re.search(r'[a-zA-Z]', l)]

    # 3. Parse each grouped entry into structured clinical fields
    structured_items = []
    overall_uncertainties = []
    conf_scores = []

    for entry_idx, entry in enumerate(grouped_entries):
        entry_text_flat = entry.replace("|", " ")

        # Skip obvious diagnostic or clinical examination lines
        if any(diag in entry_text_flat.lower() for diag in [
            "k/c/o", "c/o", "fever", "hypertension", "diabetes", "headache", "pain",
            "140/90", "120/80", "pulse", "bp", "ecg", "blood pressure"
        ]) and not any(m in entry_text_flat.lower() for m in ["tab", "mg", "smy", "od", "bd"]):
            continue

        # Extract Form
        detected_form = "Tablet" # Default assumption
        for form_pat, form_name in FORM_PATTERNS:
            if re.search(form_pat, entry_text_flat, re.IGNORECASE):
                detected_form = form_name
                break

        # Extract Strength
        detected_strength = ""
        for st_pat in STRENGTH_PATTERNS:
            st_match = re.search(st_pat, entry_text_flat, re.IGNORECASE)
            if st_match:
                match_str = st_match.group(0).lower()
                if "pos" in match_str and "my" in match_str:
                    detected_strength = "500 mg"
                elif "smy" in match_str or "smp" in match_str or "sm" in match_str:
                    num_val = re.search(r'\d+', match_str)
                    detected_strength = f"{num_val.group(0) if num_val else '5'} mg"
                else:
                    val = st_match.group(1)
                    unit = st_match.group(2) if len(st_match.groups()) > 1 else "mg"
                    detected_strength = f"{val} {unit}"
                break

        # Extract Frequency
        detected_frequency = ""
        for freq_pat, freq_label in FREQUENCY_PATTERNS:
            if re.search(freq_pat, entry_text_flat, re.IGNORECASE):
                detected_frequency = freq_label
                break

        # Extract Duration
        detected_duration = ""
        for dur_pat in DURATION_PATTERNS:
            dur_match = re.search(dur_pat, entry_text_flat, re.IGNORECASE)
            if dur_match:
                match_str = dur_match.group(0)
                if "oday" in match_str:
                    num = re.search(r'\d+', match_str)
                    detected_duration = f"{num.group(0) if num else '30'} days"
                else:
                    num = dur_match.group(1)
                    unit = dur_match.group(2) if len(dur_match.groups()) > 1 else "days"
                    if "w" in unit.lower():
                        detected_duration = f"{num} week(s)"
                    else:
                        detected_duration = f"{num} day(s)"
                break

        # Extract Instructions / Timing
        detected_instructions = ""
        for inst_pat, inst_label in INSTRUCTION_PATTERNS:
            if re.search(inst_pat, entry_text_flat, re.IGNORECASE):
                if detected_instructions:
                    detected_instructions += f", {inst_label}"
                else:
                    detected_instructions = inst_label

        # Extract Raw Medicine Name string
        raw_med_candidate = entry.split("|")[0].strip()
        clean_name = re.sub(r'^(?:tab|cap|syp|inj|adv|rx|ra\.|tb\.)\s*:?\s*', '', raw_med_candidate, flags=re.IGNORECASE).strip()
        clean_name = re.sub(r'\s*\d+.*$', '', clean_name).strip()
        clean_name = re.sub(r'^[^\w]+', '', clean_name).strip()
        clean_name = re.sub(r'[\s\-_\.:;,]+$', '', clean_name).strip()
        if not clean_name:
            clean_name = raw_med_candidate

        # Fuzzy Match against Knowledge Base
        std_name, match_score, is_matched = match_medication_candidate(clean_name)

        # Skip stray 1-2 letter noise unless verified against knowledge base
        if len(clean_name) <= 2 and not is_matched:
            continue
        
        # Determine confidence score for this item
        # Use OCR score if provided, else base on matching quality
        item_conf = line_conf_map.get(raw_med_candidate, 0.85) * 100.0

        # Clinical Validation & Uncertainty Flags
        field_flags = []
        if not is_matched:
            field_flags.append("Unverified drug: not found in clinical database")
        elif match_score < 80:
            field_flags.append(f"Fuzzy candidate match ({match_score}% similarity)")

        if not detected_strength and detected_form in ["Tablet", "Capsule"]:
            field_flags.append("Missing strength / dosage potency")

        if not detected_frequency:
            field_flags.append("Unspecified frequency")

        if item_conf < 78.0:
            field_flags.append(f"Low OCR recognition confidence ({round(item_conf, 1)}%)")

        status = "Validated" if (is_matched and len(field_flags) <= 1) else ("Needs Review" if is_matched else "Uncertain / Unverified")

        item_record = {
            "id": entry_idx + 1,
            "raw_text": entry,
            "medicine_name": clean_name if clean_name else raw_med_candidate,
            "standardized_candidate": std_name if std_name else "Manual entry needed",
            "match_confidence": match_score,
            "form": detected_form,
            "strength": detected_strength if detected_strength else "Not specified",
            "dosage": "1 unit" if detected_form in ["Tablet", "Capsule"] else "As advised",
            "frequency": detected_frequency if detected_frequency else "As directed",
            "duration": detected_duration if detected_duration else "Not specified",
            "instructions": detected_instructions if detected_instructions else "Follow doctor's instructions",
            "ocr_confidence": round(item_conf, 1),
            "status": status,
            "uncertainty_flags": field_flags
        }

        structured_items.append(item_record)
        conf_scores.append(item_conf)
        for f in field_flags:
            overall_uncertainties.append(f"Item #{entry_idx + 1} ({item_record['medicine_name']}): {f}")

    avg_conf = round(sum(conf_scores) / len(conf_scores), 1) if conf_scores else 0.0

    if avg_conf >= 85.0 and len(overall_uncertainties) <= 2:
        quality_status = "High Quality — Ready for Verification"
    elif avg_conf >= 70.0:
        quality_status = "Moderate Quality — Clinical Review Required"
    else:
        quality_status = "Low Quality / Ambiguous OCR — Caution"

    return {
        "items": structured_items,
        "overall_confidence": avg_conf,
        "quality_status": quality_status,
        "uncertainties": overall_uncertainties,
        "metadata": metadata
    }
