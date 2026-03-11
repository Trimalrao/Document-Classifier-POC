"""
main.py
-------
Entry point for the document classification pipeline.

Flow:
  1. Scan input_docs/ for PDF files
  2. Extract text from each PDF (extractor.py)
  3. Clean and normalize the text (preprocess.py)
  4. Classify the document via Ollama LLM (classifier.py)
  5. Print results to terminal
  6. Save all results to output/results.json
"""

import os
import json

from extractor import extract_text_from_pdf
from preprocess import clean_text
from classifier import classify_document

# ── Directory configuration ──────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
INPUT_DIR  = os.path.join(BASE_DIR, "input_docs")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "results.json")


def ensure_directories():
    """Create required directories if they don't exist."""
    os.makedirs(INPUT_DIR, exist_ok=True)
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_pdf_files() -> list[str]:
    """
    Return a sorted list of PDF file paths found in INPUT_DIR.

    Returns:
        list[str]: Absolute paths to each .pdf file.
    """
    if not os.path.exists(INPUT_DIR):
        print(f"[ERROR] Input directory not found: {INPUT_DIR}")
        return []

    pdf_files = [
        os.path.join(INPUT_DIR, f)
        for f in sorted(os.listdir(INPUT_DIR))
        if f.lower().endswith(".pdf")
    ]

    return pdf_files


def process_document(file_path: str) -> dict:
    """
    Run the full extraction → cleaning → classification pipeline
    for a single PDF file.

    Args:
        file_path (str): Path to the PDF file.

    Returns:
        dict: Result record with file_name, predicted_category,
              confidence_score, and reason.
    """
    file_name = os.path.basename(file_path)

    # Step 1: Extract raw text
    raw_text = extract_text_from_pdf(file_path)

    # Step 2: Clean and truncate text
    clean = clean_text(raw_text)

    # Step 3: Classify via LLM
    classification = classify_document(clean)

    return {
        "file_name"         : file_name,
        "predicted_category": classification["category"],
        "confidence_score"  : classification["confidence"],
        "reason"            : classification["reason"]
    }


def print_result(result: dict):
    """Pretty-print a single classification result to the terminal."""
    print(f"\n  Category   : {result['predicted_category']}")
    print(f"  Confidence : {result['confidence_score']:.2f}")
    print(f"  Reason     : {result['reason']}")


def save_results(results: list[dict]):
    """
    Persist all classification results to output/results.json.

    Args:
        results (list[dict]): List of result records.
    """
    # Strip the 'reason' key for the JSON output (keep only the 3 required fields)
    output_records = [
        {
            "file_name"         : r["file_name"],
            "predicted_category": r["predicted_category"],
            "confidence_score"  : r["confidence_score"]
        }
        for r in results
    ]

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(output_records, f, indent=2, ensure_ascii=False)

    print(f"\n[✓] Results saved to: {OUTPUT_FILE}")


def main():
    print("=" * 60)
    print("  Document Classification POC — powered by Ollama / llama3")
    print("=" * 60)

    ensure_directories()

    pdf_files = get_pdf_files()

    if not pdf_files:
        print(f"\n[INFO] No PDF files found in: {INPUT_DIR}")
        print("       Place your PDF documents in the input_docs/ folder and re-run.")
        return

    print(f"\n[INFO] Found {len(pdf_files)} PDF file(s) to classify.\n")

    all_results = []

    for idx, file_path in enumerate(pdf_files, start=1):
        file_name = os.path.basename(file_path)
        print(f"[{idx}/{len(pdf_files)}] Processing: {file_name}")

        result = process_document(file_path)
        print_result(result)
        all_results.append(result)

    print("\n" + "=" * 60)
    print(f"  Classification complete. {len(all_results)} document(s) processed.")
    print("=" * 60)

    save_results(all_results)


if __name__ == "__main__":
    main()
