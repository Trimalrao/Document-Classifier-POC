"""
extractor.py
------------
Handles PDF text extraction using pdfplumber.
Reads all pages of a PDF and combines their text content.
"""

import pdfplumber
import os


def extract_text_from_pdf(file_path: str) -> str:
    """
    Extract and combine text from all pages of a PDF file.

    Args:
        file_path (str): Absolute or relative path to the PDF file.

    Returns:
        str: Combined text from all pages, or empty string on failure.
    """
    extracted_pages = []

    try:
        with pdfplumber.open(file_path) as pdf:
            if len(pdf.pages) == 0:
                print(f"  [WARNING] PDF has no pages: {os.path.basename(file_path)}")
                return ""

            for page_num, page in enumerate(pdf.pages, start=1):
                try:
                    page_text = page.extract_text()
                    if page_text:
                        extracted_pages.append(page_text)
                    else:
                        print(f"  [INFO] Page {page_num} has no extractable text.")
                except Exception as page_err:
                    print(f"  [WARNING] Could not extract page {page_num}: {page_err}")

    except FileNotFoundError:
        print(f"  [ERROR] File not found: {file_path}")
        return ""
    except Exception as e:
        print(f"  [ERROR] Failed to open PDF '{os.path.basename(file_path)}': {e}")
        return ""

    combined_text = "\n".join(extracted_pages)

    if not combined_text.strip():
        print(f"  [WARNING] No text extracted from: {os.path.basename(file_path)}")
        return ""

    return combined_text
