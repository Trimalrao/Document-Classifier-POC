# Document Classifier POC

Content-driven PDF document classification using a **local LLM** (llama3 via Ollama).  
No paid APIs. No quota issues. Runs fully offline.

---

## Supported Categories

| Category       | Key Signals                                              |
|----------------|----------------------------------------------------------|
| Bank Statement | account number, debit, credit, balance, statement period |
| Payslip        | net pay, gross salary, deductions, employer, employee id |
| Tax Document   | Form 16, income tax, PAN, assessment year, TDS           |
| Others         | anything that doesn't match the above                    |

---

## Project Structure

```
document_classifier/
│
├── input_docs/          ← Place your PDF files here
├── output/
│   └── results.json     ← Classification results (auto-generated)
│
├── extractor.py         ← PDF text extraction (pdfplumber)
├── preprocess.py        ← Text cleaning & normalization
├── classifier.py        ← LLM classification via Ollama API
├── main.py              ← Pipeline orchestrator (entry point)
└── requirements.txt
```

---

## Setup & Usage

### 1. Install Ollama

Download and install from [https://ollama.com](https://ollama.com), then start the server:

```bash
ollama serve
```

### 2. Pull the llama3 model

```bash
ollama pull llama3
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Add PDFs

Place your PDF documents inside the `input_docs/` folder.

### 5. Run the classifier

```bash
python main.py
```

---

## Example Terminal Output

```
============================================================
  Document Classification POC — powered by Ollama / llama3
============================================================

[INFO] Found 3 PDF file(s) to classify.

[1/3] Processing: bank_statement.pdf
  Category   : Bank Statement
  Confidence : 0.91
  Reason     : Contains transaction history and account balance.

[2/3] Processing: payslip_march.pdf
  Category   : Payslip
  Confidence : 0.95
  Reason     : Mentions net pay, gross salary, and employee deductions.

[3/3] Processing: random_letter.pdf
  Category   : Others
  Confidence : 0.60
  Reason     : Does not match any specific financial document pattern.

============================================================
  Classification complete. 3 document(s) processed.
============================================================

[✓] Results saved to: output/results.json
```

---

## Example output/results.json

```json
[
  {
    "file_name": "bank_statement.pdf",
    "predicted_category": "Bank Statement",
    "confidence_score": 0.91
  },
  {
    "file_name": "payslip_march.pdf",
    "predicted_category": "Payslip",
    "confidence_score": 0.95
  },
  {
    "file_name": "random_letter.pdf",
    "predicted_category": "Others",
    "confidence_score": 0.60
  }
]
```

---

## How It Works

```
PDF File
   │
   ▼
extractor.py       → pdfplumber extracts raw text from all pages
   │
   ▼
preprocess.py      → lowercase, remove special chars, truncate to 3000 chars
   │
   ▼
classifier.py      → sends text to Ollama (llama3) with structured prompt
   │                  receives JSON: { category, confidence, reason }
   ▼
main.py            → prints results + writes output/results.json
```

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `Cannot connect to Ollama` | Run `ollama serve` in a separate terminal |
| `model not found` | Run `ollama pull llama3` |
| Empty classification results | Ensure PDFs contain selectable text (not scanned images) |
| Slow inference | Normal for large models on CPU — GPU recommended for speed |
