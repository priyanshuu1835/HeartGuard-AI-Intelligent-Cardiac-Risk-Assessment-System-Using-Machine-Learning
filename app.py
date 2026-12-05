from flask import Flask, render_template, request, session, redirect, url_for, jsonify, flash
from werkzeug.utils import secure_filename
from pathlib import Path
import re
import tempfile
from datetime import datetime
import json
import os
import sys

# Add parent directory to path
sys.path.insert(0, os.path.dirname(__file__))
from model import predict as predict_disease

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'change-this-secret-key-before-deployment')
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_REPORTS = {'pdf', 'png', 'jpg', 'jpeg', 'tif', 'tiff', 'bmp'}

# ─── Helpers ──────────────────────────────────────────────────────────────────

def get_history():
    return session.get('history', [])

def add_to_history(data):
    history = get_history()
    history.insert(0, data)
    session['history'] = history[:20]  # keep last 20


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/dashboard')
def dashboard():
    history = get_history()
    recent = history[:5] if history else []

    # Stats
    total = len(history)
    high_risk = sum(1 for h in history if h['risk_level'] == 'high')
    low_risk = sum(1 for h in history if h['risk_level'] == 'low')
    avg_risk = round(sum(h['risk_percent'] for h in history) / total, 1) if total else 0

    # Trend data for chart (last 7 predictions)
    trend_data = [{'date': h['date'], 'risk': h['risk_percent']} for h in history[:7]][::-1]

    return render_template('dashboard.html',
        recent=recent,
        total=total,
        high_risk=high_risk,
        low_risk=low_risk,
        avg_risk=avg_risk,
        trend_data=json.dumps(trend_data)
    )


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'POST':
        try:
            # Extract features from form
            features = [
                int(request.form.get('age', 50)),
                int(request.form.get('sex', 1)),
                int(request.form.get('cp', 0)),
                int(request.form.get('trestbps', 120)),
                int(request.form.get('chol', 200)),
                int(request.form.get('fbs', 0)),
                int(request.form.get('restecg', 0)),
                int(request.form.get('thalach', 150)),
                int(request.form.get('exang', 0)),
                float(request.form.get('oldpeak', 0.0)),
                int(request.form.get('slope', 1)),
                int(request.form.get('ca', 0)),
                int(request.form.get('thal', 2)),
            ]

            result = predict_disease(features)

            # Build record
            record = {
                'id': len(get_history()) + 1,
                'date': datetime.now().strftime('%d %b %Y, %H:%M'),
                'timestamp': datetime.now().isoformat(),
                'age': features[0],
                'sex': 'Male' if features[1] == 1 else 'Female',
                'risk_percent': result['risk_percent'],
                'risk_level': result['risk_level'],
                'risk_label': result['risk_label'],
                'risk_color': result['risk_color'],
                'prediction': result['prediction'],
                'feature_importance': result['feature_importance'],
                'shap_available': result.get('shap_available', False),
                'lime_available': result.get('lime_available', False),
                'shap_factors': result.get('shap_factors', []),
                'lime_factors': result.get('lime_factors', []),
                'explanation_note': result.get('explanation_note', 'Explanations describe model behaviour, not medical causation.'),
                'features': {
                    'age': features[0],
                    'sex': features[1],
                    'cp': features[2],
                    'trestbps': features[3],
                    'chol': features[4],
                    'fbs': features[5],
                    'restecg': features[6],
                    'thalach': features[7],
                    'exang': features[8],
                    'oldpeak': features[9],
                    'slope': features[10],
                    'ca': features[11],
                    'thal': features[12],
                }
            }

            add_to_history(record)
            session['last_result'] = record
            session.pop('ocr_text', None)
            session.pop('ocr_fields', None)
            session.pop('ocr_filename', None)

            return redirect(url_for('result'))

        except Exception as e:
            return render_template('predict.html', error=str(e))

    return render_template('predict.html')


@app.route('/result')
def result():
    record = session.get('last_result')
    if not record:
        return redirect(url_for('predict'))

    recommendations = get_recommendations(record)
    return render_template('result.html',
        result=record,
        recommendations=recommendations,
        feature_importance_json=json.dumps(record.get('feature_importance', []))
    )


@app.route('/history')
def history():
    hist = get_history()
    return render_template('history.html', history=hist)


@app.route('/about')
def about():
    return render_template('about.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """JSON API endpoint for predictions."""
    data = request.get_json()
    try:
        features = [
            int(data.get('age', 50)),
            int(data.get('sex', 1)),
            int(data.get('cp', 0)),
            int(data.get('trestbps', 120)),
            int(data.get('chol', 200)),
            int(data.get('fbs', 0)),
            int(data.get('restecg', 0)),
            int(data.get('thalach', 150)),
            int(data.get('exang', 0)),
            float(data.get('oldpeak', 0.0)),
            int(data.get('slope', 1)),
            int(data.get('ca', 0)),
            int(data.get('thal', 2)),
        ]
        result = predict_disease(features)
        return jsonify({'success': True, **result})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400



# ─── OCR report intake (PDF + image) ─────────────────────────────────────────
def extract_report_text(path, extension):
    """Extract selectable PDF text first; OCR scanned PDFs/images with Tesseract."""
    text = ''
    if extension == 'pdf':
        try:
            import fitz  # PyMuPDF
            doc = fitz.open(path)
            text = '\n'.join(page.get_text('text') for page in doc)
            if len(text.strip()) < 30:
                import pytesseract
                from PIL import Image
                pages = []
                for page in doc:
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
                    img = Image.frombytes('RGB', [pix.width, pix.height], pix.samples)
                    pages.append(pytesseract.image_to_string(img))
                text = '\n'.join(pages)
        except Exception as exc:
            raise RuntimeError('Could not read this PDF. Check that PyMuPDF and Tesseract are installed: ' + str(exc))
    else:
        try:
            from PIL import Image
            import pytesseract
            text = pytesseract.image_to_string(Image.open(path))
        except Exception as exc:
            raise RuntimeError('Could not OCR this image. Check Pillow and Tesseract installation: ' + str(exc))
    return text


def parse_report_fields(text):
    """Conservative label/value extraction. Unmatched values remain blank for manual entry."""
    patterns = {
        'age': [r'\bage\s*[:=-]?\s*(\d{1,3})\b'],
        'trestbps': [r'(?:blood pressure|bp|systolic pressure|resting bp)\s*[:=-]?\s*(\d{2,3})'],
        'chol': [r'(?:total cholesterol|cholesterol|serum chol)\s*[:=-]?\s*(\d{2,3})'],
        'thalach': [r'(?:max(?:imum)? heart rate|max hr|heart rate)\s*[:=-]?\s*(\d{2,3})'],
        'oldpeak': [r'(?:st depression|oldpeak)\s*[:=-]?\s*(\d+(?:\.\d+)?)'],
    }
    result = {}
    normalized = re.sub(r'[,;]', ' ', text.lower())
    for key, expressions in patterns.items():
        for pattern in expressions:
            match = re.search(pattern, normalized, re.I)
            if match:
                result[key] = match.group(1)
                break
    # Sex is only inferred from an explicit label, never from a person's name.
    m = re.search(r'\b(?:sex|gender)\s*[:=-]?\s*(male|female|m|f)\b', normalized, re.I)
    if m:
        result['sex'] = '1' if m.group(1).lower() in ('male', 'm') else '0'
    return result


@app.route('/report-upload', methods=['GET', 'POST'])
def report_upload():
    if request.method == 'POST':
        uploaded = request.files.get('report')
        if not uploaded or not uploaded.filename:
            flash('Choose a PDF or image report first.', 'error')
            return redirect(url_for('report_upload'))
        filename = secure_filename(uploaded.filename)
        ext = filename.rsplit('.', 1)[-1].lower() if '.' in filename else ''
        if ext not in ALLOWED_REPORTS:
            flash('Supported formats: PDF, PNG, JPG, JPEG, TIFF and BMP.', 'error')
            return redirect(url_for('report_upload'))
        saved = os.path.join(UPLOAD_FOLDER, filename)
        # Avoid collisions and keep the upload only for the OCR request.
        stem, suffix = os.path.splitext(filename)
        counter = 1
        while os.path.exists(saved):
            saved = os.path.join(UPLOAD_FOLDER, f'{stem}_{counter}{suffix}')
            counter += 1
        uploaded.save(saved)
        try:
            extracted = extract_report_text(saved, ext)
            if not extracted.strip():
                raise RuntimeError('No readable text found. Try a clearer scan or enter the values manually.')
            session['ocr_text'] = extracted[:12000]
            session['ocr_fields'] = parse_report_fields(extracted)
            session['ocr_filename'] = filename
            return redirect(url_for('report_review'))
        except Exception as exc:
            flash(str(exc), 'error')
            return redirect(url_for('report_upload'))
        finally:
            try: os.remove(saved)
            except OSError: pass
    return render_template('report_upload.html')


@app.route('/report-review')
def report_review():
    if not session.get('ocr_text'):
        return redirect(url_for('report_upload'))
    return render_template('report_review.html',
        extracted_text=session.get('ocr_text', ''),
        fields=session.get('ocr_fields', {}),
        filename=session.get('ocr_filename', 'Uploaded report'))


# ─── Gemini conversational health information assistant ─────────────────────
@app.route('/assistant')
def assistant():
    return render_template('assistant.html')


@app.route('/api/assistant', methods=['POST'])
def assistant_api():
    data = request.get_json(silent=True) or {}
    message = (data.get('message') or '').strip()
    if not message or len(message) > 4000:
        return jsonify({'success': False, 'error': 'Enter a message up to 4,000 characters.'}), 400
    api_key = os.environ.get('GEMINI_API_KEY')
    if not api_key:
        return jsonify({'success': False, 'error': 'Gemini is not configured. Add GEMINI_API_KEY to your environment.'}), 503
    try:
        from google import genai
        client = genai.Client(api_key=api_key)
        prompt = (
            'You are HeartGuard Assistant, an empathetic health-information assistant. '
            'Provide general educational information, ask clarifying questions when useful, '
            'and suggest safe next steps. Never diagnose, calculate a clinical risk score, '
            'prescribe medicines, or tell users to start/stop treatment. Encourage a qualified '
            'clinician for personal symptoms or test interpretation. If the user reports severe/new '
            'chest pain, severe breathing difficulty, fainting, or stroke signs, tell them to seek '
            'emergency help immediately (India: 112). Be clear that this is not medical care.\\n\\n'
            f'User message: {message}'
        )
        response = client.models.generate_content(model='gemini-2.5-flash', contents=prompt)
        answer = getattr(response, 'text', None) or 'I could not generate a response. Please try again.'
        return jsonify({'success': True, 'answer': answer})
    except Exception as exc:
        return jsonify({'success': False, 'error': 'Gemini request failed: ' + str(exc)}), 502


@app.route('/clear-history')
def clear_history():
    session.pop('history', None)
    return redirect(url_for('history'))


# ─── Recommendation Engine ────────────────────────────────────────────────────

def get_recommendations(record):
    recs = []
    f = record.get('features', {})
    risk_level = record.get('risk_level', 'low')

    if f.get('chol', 0) > 240:
        recs.append({
            'icon': '🥗',
            'title': 'Manage Cholesterol',
            'desc': 'Your cholesterol is elevated. Consider a low-fat diet rich in fiber and consult your doctor about medication options.',
            'severity': 'warning'
        })

    if f.get('trestbps', 0) > 140:
        recs.append({
            'icon': '💊',
            'title': 'Blood Pressure Control',
            'desc': 'Resting blood pressure is high. Reduce sodium intake, exercise regularly, and monitor daily.',
            'severity': 'warning'
        })

    if f.get('thalach', 200) < 120:
        recs.append({
            'icon': '🏃',
            'title': 'Improve Cardiovascular Fitness',
            'desc': 'Your maximum heart rate is lower than expected. Gradual aerobic exercise can improve heart function.',
            'severity': 'info'
        })

    if f.get('exang', 0) == 1:
        recs.append({
            'icon': '⚠️',
            'title': 'Exercise-Induced Angina Detected',
            'desc': 'You reported chest pain during exercise. Please consult a cardiologist immediately for an ECG stress test.',
            'severity': 'danger'
        })

    if f.get('fbs', 0) == 1:
        recs.append({
            'icon': '🩸',
            'title': 'Blood Sugar Management',
            'desc': 'Fasting blood sugar >120 mg/dl detected. Monitor glucose levels and follow a diabetic-friendly diet.',
            'severity': 'warning'
        })

    if f.get('ca', 0) > 0:
        recs.append({
            'icon': '🫀',
            'title': 'Coronary Artery Assessment',
            'desc': f'{f["ca"]} major vessel(s) show blockage indicators. Consult a cardiologist for angiography.',
            'severity': 'danger'
        })

    if risk_level == 'low':
        recs.append({
            'icon': '✅',
            'title': 'Keep Up the Healthy Habits',
            'desc': 'Your heart health indicators are good! Maintain regular exercise, a balanced diet, and annual check-ups.',
            'severity': 'success'
        })
    elif risk_level == 'high':
        recs.append({
            'icon': '🏥',
            'title': 'Seek Medical Attention',
            'desc': 'Your risk score is high. Please schedule an appointment with a cardiologist as soon as possible.',
            'severity': 'danger'
        })

    if not recs:
        recs.append({
            'icon': '💙',
            'title': 'Monitor Regularly',
            'desc': 'Continue monitoring your heart health metrics every 3-6 months.',
            'severity': 'info'
        })

    return recs


# ─── Context Processors ───────────────────────────────────────────────────────

@app.context_processor
def inject_globals():
    return {
        'history_count': len(get_history()),
        'current_year': datetime.now().year
    }


if __name__ == '__main__':
    app.run(debug=True, port=5000)
