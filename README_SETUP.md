# HeartGuard AI — upgraded Flask project

This package preserves the existing HeartGuard pages and adds:
- **Report OCR**: accepts PDF and common image formats (PNG/JPG/JPEG/TIFF/BMP), up to 10 MB.
- **Report review**: extracts selected explicitly labelled values, pre-fills the assessment review form, and lets the user correct/complete all 13 model inputs before prediction.
- **AI Assistant**: a Gemini-powered conversational page for general health information and safe next-step guidance.

## Requirements
- Python 3.10–3.12 recommended (the ML/OCR dependencies may not yet support every newest Python release).
- Tesseract OCR installed on Windows for image OCR and scanned-PDF OCR.
- A Gemini API key from Google AI Studio for the assistant.
- Internet connection for Gemini. Existing external frontend assets (Google Fonts, Font Awesome, Chart.js) also load from CDNs.

## Windows setup (PowerShell)
1. Extract this ZIP to a folder such as `D:\HeartGuard`.
2. Install Tesseract OCR for Windows. Keep the default install path or add its install folder to PATH. If needed, configure `pytesseract.pytesseract.tesseract_cmd` in `app.py` to the installed `tesseract.exe` path.
3. Open PowerShell in the extracted `heartguard` folder:
   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```
4. Set environment variables (replace the values):
   ```powershell
   $env:FLASK_SECRET_KEY = "use-a-long-random-secret"
   $env:GEMINI_API_KEY = "your-gemini-api-key"
   ```
5. Start the app:
   ```powershell
   python app.py
   ```
6. Open `http://127.0.0.1:5000`.

## New workflow
1. Open **Report OCR** from the sidebar.
2. Upload a PDF or image. Digital PDF text is extracted directly; scanned PDFs and images use Tesseract.
3. Inspect the pre-filled values, correct them against the source report, and manually complete fields OCR could not identify.
4. Submit to run the existing Random Forest assessment and view the existing result/history/XAI pages.
5. Open **AI Assistant** to chat with Gemini.

## Important implementation notes
- OCR is deliberately conservative: it only attempts age, sex (when explicitly labelled), resting BP, cholesterol, maximum heart rate and ST depression. It does not guess missing clinical categories. The remaining form fields are manual.
- The current model expects 13 Cleveland-dataset encoded inputs. A general hospital/lab report may not contain all of them; never infer chest-pain, ECG, exercise, vessel or thalassemia codes from unrelated report text.
- The original project stores assessment history in Flask's signed client session cookie, not a relational database. This upgrade preserves that behaviour.
- Uploaded files are removed after extraction. Extracted text/fields are kept in the Flask session temporarily for the review page.
- Gemini receives the chat message when the user sends it. Do not send identifying information. The server reads `GEMINI_API_KEY` from the environment and does not hard-code it.
- The assistant is not a medical device. It must not be used for diagnosis or treatment. Emergency symptoms require emergency services.
- The bundled `model.pkl` is preserved from the uploaded project. Model quality claims in the original UI are not independently revalidated by this upgrade.
- The `venv` folder from the source ZIP was intentionally excluded; recreate a clean environment using the steps above.
