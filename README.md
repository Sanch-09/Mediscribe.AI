# MediScribe AI 💊
### AI-Powered Prescription Understanding System

MediScribe AI is an intelligent prescription understanding system designed to simplify the process of reading and interpreting handwritten medical prescriptions. It combines Optical Character Recognition (OCR), image processing, and Natural Language Processing (NLP) to extract and organize relevant information from prescription images.

The project aims to make prescription information more accessible, structured, and easier to manage through a user-friendly web application.

## ✨ Features

- **Prescription Image Upload:** Upload prescription images for automated processing.
- **Image Preprocessing:** Improve image quality using image-processing techniques to support better text recognition.
- **Optical Character Recognition (OCR):** Extract text from prescription images.
- **NLP-Based Prescription Parsing:** Process extracted text to identify and organize potential medicine-related information.
- **Prescription History:** Maintain and access previously processed prescriptions.
- **Medicine Information Management:** View and organize extracted prescription details.
- **Prescription Comparison:** Compare prescription information.
- **User Authentication:** Login and signup functionality.
- **Refill and Schedule Management:** Support prescription refill and medication scheduling workflows.
- **Image Quality Checking:** Evaluate uploaded prescription images before processing.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| OpenCV | Image preprocessing |
| OCR | Text extraction from prescription images |
| Natural Language Processing (NLP) | Prescription text parsing |
| Flask | Web application framework |
| HTML & CSS | Frontend interface |
| SQLite | Database management |

## 📂 Project Structure

```text
MediScribe-AI/
│
├── app.py
├── db.py
├── enhanced_ocr.py
├── prescription_ocr.py
├── nlp_prescription_parser.py
├── image_trainer.py
├── requirements.txt
│
├── templates/
│   ├── index.html
│   ├── login.html
│   ├── signup.html
│   ├── results.html
│   ├── history.html
│   ├── compare.html
│   ├── schedule.html
│   ├── refill.html
│   ├── quality_check.html
│   ├── training.html
│   └── about.html
│
├── test_complete_system.py
├── test_debug_ocr.py
├── test_e2e_integration.py
├── test_parser.py
├── test_quick_parse.py
│
├── README.md
└── .gitignore
```

## ⚙️ Installation and Setup

Follow these steps to run MediScribe AI locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Sanch-09/Mediscribe.AI.git
```

### 2. Navigate to the Project Directory

```bash
cd Mediscribe.AI
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

Install and configure any additional OCR engine required by the project's OCR implementation.

### 6. Run the Application

```bash
python app.py
```

Open your browser and visit the local URL displayed in the terminal (typically `http://127.0.0.1:5000/`).

## 🔄 How It Works

1. **Upload:** The user uploads an image of a medical prescription.
2. **Preprocessing:** The image is processed to improve readability and prepare it for text extraction.
3. **Text Extraction:** OCR technology extracts text from the prescription image.
4. **Text Processing:** NLP-based parsing processes the extracted text and identifies potential medicine-related details.
5. **Results:** The extracted information is presented in a structured format through the web interface.
6. **Management:** Users can access available features for prescription history, comparison, scheduling, and refill management.

## 🚀 Future Enhancements

- Improve OCR accuracy for complex and handwritten prescriptions.
- Integrate advanced deep-learning-based handwriting recognition.
- Expand medicine-name recognition using a verified medical database.
- Improve dosage, frequency, and duration extraction.
- Add multilingual prescription recognition.
- Develop a mobile-friendly application.
- Introduce secure cloud-based storage and synchronization.
- Enhance prescription validation and error detection.

## ⚠️ Disclaimer

MediScribe AI is an academic project intended for educational and experimental purposes. OCR and NLP outputs may contain errors, particularly when processing unclear or handwritten prescriptions.

The extracted information should always be verified by a qualified healthcare professional. This application is not intended to provide medical diagnoses, prescribe medication, or replace professional medical advice.

## 👩‍💻 Author

**Sanch**

GitHub: [@Sanch-09](https://github.com/Sanch-09)

---

⭐ If you find this project interesting, consider giving the repository a star!
