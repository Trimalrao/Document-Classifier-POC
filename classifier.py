"""
classifier.py
-------------
Hybrid classifier: Weighted Keyword Scoring (primary) + Ollama LLM (fallback).
Works for both PDFs and images (OCR text). Includes utility-bill override.
"""

import re
import json
import requests

OLLAMA_URL   = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3"
VALID_CATEGORIES = {"Bank Statement", "Payslip", "Tax Document", "Others"}

# Lower threshold so partial OCR text from images still classifies
HIGH_CONFIDENCE_THRESHOLD = 3


# ── Keyword rules ─────────────────────────────────────────────────────────────
KEYWORD_RULES = {

    "Bank Statement": [
        (r"bank\s*(account)?\s*statement",        4),
        (r"account\s*statement",                  4),
        (r"customer\s*statement",                 4),
        (r"current\s*account\s*statement",        4),
        (r"card\s*account\s*statement",           4),
        (r"debit\s*card\s*statement",             3),
        (r"statement\s*of\s*(account|transactions)", 4),
        (r"opening\s*balance",                    3),
        (r"closing\s*balance",                    3),
        (r"balance\s*(b/f|brought\s*forward|forward)", 3),
        (r"statement\s*(period|date|between)",    3),
        (r"account\s*(number|no\.?|#|id)",        3),
        (r"savings\s*account",                    2),
        (r"checking\s*account",                   2),
        (r"current\s*account",                    2),
        (r"\bwithdrawal",                         2),
        (r"\bdeposit",                            2),
        (r"transaction\s*(detail|date|id|no|s)?", 2),
        (r"atm\s*(withdrawal|cash)",              2),
        (r"direct\s*deposit",                     2),
        (r"\bdr\b.{0,15}\bcr\b",                  2),
        (r"money\s*(in|out)",                     2),
        (r"payments?\s*(in|out)",                 2),
        (r"\bifsc\b",                             2),
        (r"\bmicr\b",                             2),
        (r"branch\s*(name|code|address)?",        2),
        (r"\b(upi|neft|imps|rtgs)\b",             2),
        (r"\biban\b",                             2),
        (r"sort\s*code",                          2),
        (r"\bdebit\b",                            1),
        (r"\bcredit\b",                           1),
        (r"\b(axis|icici|hdfc|sbi|pnb|kotak|union\s*bank|canara|barclays|hsbc|gtbank|natwest|citibank|lloyds)\b", 3),
    ],

    "Payslip": [
        (r"pay\s*slip",                           5),
        (r"\bpayslip\b",                          5),
        (r"salary\s*slip",                        5),
        (r"salary\s*certificate",                 4),
        (r"pay\s*slip\s*for\s*(the\s*)?month",    5),
        (r"system\s*generated\s*payslip",         5),
        (r"basic\s*(pay|salary)",                 3),
        (r"net\s*(pay|salary|amount\s*payable)",  3),
        (r"gross\s*(salary|pay)",                 3),
        (r"total\s*earnings",                     3),
        (r"take\s*home\s*pay",                    3),
        (r"net\s*amount\s*payable",               3),
        (r"total\s*deductions",                   3),
        (r"house\s*rent\s*allowance",             2),
        (r"dearness\s*allowance",                 2),
        (r"transport\s*allowance",                2),
        (r"\bhra\b",                              2),
        (r"(meal|food|medical)\s*allowance",      2),
        (r"overtime\s*(pay)?",                    2),
        (r"incentive\s*pay",                      2),
        (r"\bcca\b",                              1),
        (r"provident\s*fund",                     2),
        (r"nps\s*contribution",                   2),
        (r"\bpf\s*(account)?",                    2),
        (r"pli\s*premium",                        2),
        (r"\bepf\b",                              2),
        (r"\besi\b",                              1),
        (r"professional\s*tax",                   2),
        (r"employee\s*(name|id|no\.?|number)",    2),
        (r"emp\s*(id|no\.?)",                     2),
        (r"\bdesignation\b",                      2),
        (r"\bdepartment\b",                       1),
        (r"working\s*days",                       2),
        (r"worked\s*days",                        2),
        (r"date\s*of\s*joining",                  2),
        (r"pay\s*(period|date)",                  2),
        (r"\buan\b",                              2),
        (r"\bpran\b",                             2),
        (r"\bemployer\b",                         1),
    ],

    "Tax Document": [
        (r"form\s*(no\.?\s*)?16",                 5),
        (r"itr[\s\-]?[v1-9]",                     5),
        (r"income\s*tax\s*return",                5),
        (r"return\s*verification\s*form",         4),
        (r"\bsahaj\b",                            4),
        (r"indian\s*income\s*tax",                4),
        (r"income[\s-]tax\s*act",                 4),
        (r"tax\s*deducted\s*at\s*source",         4),
        (r"\btds\b",                              3),
        (r"section\s*203",                        4),
        (r"section\s*1(92|93|94)",                3),
        (r"section\s*200",                        3),
        (r"section\s*17",                         2),
        (r"chapter\s*vi[\s-]?a",                  3),
        (r"\b80c\b",                              2),
        (r"\b80ccc\b",                            2),
        (r"\b80ccd\b",                            2),
        (r"\b80g\b",                              1),
        (r"\bpan\b",                              2),
        (r"\btan\b",                              2),
        (r"assessment\s*year",                    4),
        (r"cit\s*\(tds\)",                        4),
        (r"\btraces\b",                           3),
        (r"\bchallan\b",                          3),
        (r"bsr\s*code",                           3),
        (r"\bdeductor\b",                         3),
        (r"\bdeductee\b",                         3),
        (r"gross\s*total\s*income",               3),
        (r"taxable\s*(total\s*)?income",          3),
        (r"tax\s*payable",                        2),
        (r"tax\s*(paid|deducted)",                2),
        (r"advance\s*tax",                        2),
        (r"self\s*assessment\s*tax",              2),
        (r"\bsurcharge\b",                        2),
        (r"education\s*cess",                     3),
        (r"rebate\s*under\s*section\s*87a",       3),
        (r"authorised\s*signatory",               2),
        (r"certificate\s*(no\.?|number)",         2),
        (r"part\s*[ab]",                          1),
    ],
}


# ── Utility bill override (weighted) ─────────────────────────────────────────
# Score >= threshold → classify as Others regardless of other scores
UTILITY_PATTERNS = [
    (r"electricity\s*bill",                       2),
    (r"electric\s*charges",                       2),
    (r"gas\s*(bill|charges)",                     2),
    (r"water\s*(bill|charges|supply|board|sewerage)", 2),
    (r"utility\s*bill",                           2),
    (r"dominion\s*energy",                        2),
    (r"\b(bescom|bwssb|mseb|tneb|wbsedcl|kseb|cesc)\b", 2),
    (r"bangalore\s*water\s*supply",               2),
    (r"previous\s*bill\s*amount",                 2),
    (r"summary\s*of\s*current\s*charges",         2),
    (r"current\s*charges",                        1),
    (r"amount\s*due",                             1),
    (r"date\s*due",                               1),
    (r"bill\s*(no\.?|number|date|month)",         1),
    (r"meter\s*(reading|charges)",                2),
    (r"consumption\s*(lts|units|kwh|liters?)",    2),
    (r"(sanitary|sewerage)\s*charges",            2),
    (r"lpsc\s*for\s*\d+\s*days",                  2),
    (r"derived\s*connected\s*load",               2),
    (r"epayment\s*received",                      1),
    (r"service\s*charge\s*amount\s*due",          2),
]
UTILITY_THRESHOLD = 4


# ── Scoring functions ─────────────────────────────────────────────────────────

def _utility_score(text: str) -> int:
    return sum(w for p, w in UTILITY_PATTERNS
               if re.search(p, text, re.IGNORECASE))


def _score_text(text: str) -> dict:
    scores = {cat: 0 for cat in VALID_CATEGORIES}
    for category, rules in KEYWORD_RULES.items():
        for pattern, weight in rules:
            if re.search(pattern, text, re.IGNORECASE):
                scores[category] += weight
    return scores


def _rule_based_classify(text: str) -> dict | None:
    # ── Utility bill override ─────────────────────────────────────────────────
    u_score = _utility_score(text)
    if u_score >= UTILITY_THRESHOLD:
        print(f"  [INFO] Utility bill detected (score={u_score}) → Others")
        return {
            "category"  : "Others",
            "confidence": min(0.99, 0.70 + u_score / 30),
            "reason"    : "Document appears to be a utility/service bill (electricity, water, gas, etc.).",
            "method"    : "rule-based-utility"
        }

    scores = _score_text(text)
    print(f"  [Scores] {scores}")

    sorted_cats = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_cat,    top_score    = sorted_cats[0]
    second_cat, second_score = sorted_cats[1]

    if top_score == 0:
        return {
            "category"  : "Others",
            "confidence": 0.5,
            "reason"    : "No recognisable financial document keywords found.",
            "method"    : "rule-based"
        }

    margin = top_score - second_score
    if top_score >= HIGH_CONFIDENCE_THRESHOLD and margin >= 2:
        confidence = min(0.99, 0.70 + (top_score / 50))
        return {
            "category"  : top_cat,
            "confidence": round(confidence, 2),
            "reason"    : f"Keyword scoring: {top_cat} ({top_score} pts) vs {second_cat} ({second_score} pts).",
            "method"    : "rule-based"
        }

    print(f"  [INFO] Scores ambiguous (top={top_score}, margin={margin}). Escalating to LLM...")
    return None


# ── LLM fallback ─────────────────────────────────────────────────────────────

CLASSIFICATION_PROMPT = """You are an expert document classification system.

Classify the following text (may contain OCR noise) into EXACTLY ONE category:
- Bank Statement
- Payslip
- Tax Document
- Others

Rules:
- Bank Statement : account number, statement period, opening/closing balance,
                   transaction history (debits/credits/withdrawals/deposits), bank name.
- Payslip        : employee name, pay period, basic pay, net pay, earnings & deductions,
                   salary breakdown. Title often says "Pay Slip" or "Salary Certificate".
- Tax Document   : Form No.16, ITR forms, income tax act, PAN, TAN, TDS,
                   assessment year, challan, deductor/deductee, gross total income.
- Others         : utility bills (electricity/water/gas), invoices, or anything else.

NOTE: OCR may garble words — focus on recognisable key terms despite noise.

Return ONLY valid JSON — no markdown:
{{
  "category": "<category>",
  "confidence": <0.0 to 1.0>,
  "reason": "<one sentence>"
}}

Document text:
{text}
"""


def _parse_llm_response(raw: str) -> dict:
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*?\}", raw, re.DOTALL)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {"category": "Others", "confidence": 0.0, "reason": "LLM response could not be parsed."}


def _llm_classify(text: str) -> dict | None:
    payload = {"model": OLLAMA_MODEL, "prompt": CLASSIFICATION_PROMPT.format(text=text), "stream": False}
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=120)
        r.raise_for_status()
        result = _parse_llm_response(r.json().get("response", ""))
        result["method"] = "llm"
        return result
    except requests.exceptions.ConnectionError:
        print("  [ERROR] Cannot connect to Ollama.")
    except requests.exceptions.Timeout:
        print("  [ERROR] Ollama timed out.")
    except Exception as e:
        print(f"  [ERROR] LLM error: {e}")
    return None


# ── Public entry point ────────────────────────────────────────────────────────

def classify_document(text: str) -> dict:
    """
    Classify a document. Works for PDF text and OCR image text.
    """
    if not text or not text.strip():
        return {
            "category"  : "Others",
            "confidence": 0.0,
            "reason"    : "Empty document — no text available for classification."
        }

    result = _rule_based_classify(text)

    if result is None:
        llm_result = _llm_classify(text)
        if llm_result is not None:
            result = llm_result
        else:
            scores   = _score_text(text)
            best_cat = max(scores, key=scores.get)
            result = {
                "category"  : best_cat if scores[best_cat] > 0 else "Others",
                "confidence": 0.5,
                "reason"    : "Determined by keyword scoring (LLM unavailable).",
                "method"    : "rule-based-fallback"
            }

    if result.get("category") not in VALID_CATEGORIES:
        result["category"] = "Others"

    try:
        result["confidence"] = max(0.0, min(1.0, float(result.get("confidence", 0.5))))
    except (TypeError, ValueError):
        result["confidence"] = 0.5

    return result