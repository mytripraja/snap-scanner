from __future__ import annotations

import io
import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime
from enum import Enum
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from paddleocr import PaddleOCR
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ocr_engine: Optional[PaddleOCR] = None


# ---------------------------------------------------------------------------
# Pydantic response model
# ---------------------------------------------------------------------------

class PaymentMode(str, Enum):
    UPI = "UPI"
    NEFT = "NEFT"
    RTGS = "RTGS"
    IMPS = "IMPS"
    UNKNOWN = "UNKNOWN"


class TransactionResult(BaseModel):
    amount: Optional[float] = None
    status: Optional[str] = None
    utrNumber: Optional[str] = None
    platform: Optional[str] = None
    paymentMode: str = PaymentMode.UPI.value
    senderName: Optional[str] = None
    receiverName: Optional[str] = None
    transactionDate: Optional[str] = None


# ---------------------------------------------------------------------------
# Lifespan – load PaddleOCR once at startup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    global ocr_engine
    logger.info("Loading PaddleOCR model …")
    ocr_engine = PaddleOCR(use_angle_cls=True, lang="en", show_log=False)
    logger.info("PaddleOCR model loaded and ready.")
    yield
    logger.info("Shutting down – releasing OCR resources.")
    ocr_engine = None


app = FastAPI(
    title="Snap Scanner – Indian Payment Screenshot OCR",
    version="1.0.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# OpenCV image preprocessing pipeline
# ---------------------------------------------------------------------------

TARGET_WIDTH = 800
TARGET_HEIGHT = 1024


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Full preprocessing pipeline with gradient-background fallback.

    Returns the best single-channel image for OCR.  If adaptive
    thresholding destroys too much content (detected via high pixel-
    variance collapse), the denoised grayscale is returned instead.
    """

    # Decode bytes to numpy array
    nparr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image – unsupported or corrupt file.")

    # Resize to consistent dimensions (preserve aspect ratio, pad if needed)
    img = _resize_with_padding(img, TARGET_WIDTH, TARGET_HEIGHT)

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=12)

    # Adaptive thresholding for varying screenshot brightness / dark-mode UIs
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10,
    )

    # Light morphological cleanup
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    # --- Gradient-background fallback ---
    # Heavy thresholding on gradient UIs (PhonePe purple, Paytm blue cards)
    # collapses variance.  If the binary image has < 15 % non-zero pixels
    # the denoised grayscale is more OCR-friendly.
    white_ratio = np.count_nonzero(cleaned) / cleaned.size
    if white_ratio < 0.15:
        logger.info(
            "Thresholding produced sparse output (%.1f %% white) – "
            "falling back to denoised grayscale.",
            white_ratio * 100,
        )
        return denoised

    return cleaned


def _resize_with_padding(img: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Resize image to target dimensions while preserving aspect ratio with black padding."""
    h, w = img.shape[:2]
    scale = min(target_w / w, target_h / h)
    new_w, new_h = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y_offset = (target_h - new_h) // 2
    x_offset = (target_w - new_w) // 2
    canvas[y_offset : y_offset + new_h, x_offset : x_offset + new_w] = resized
    return canvas


# ---------------------------------------------------------------------------
# Regex-based transaction detail parser
# ---------------------------------------------------------------------------

_AMOUNT_RE = re.compile(
    r"(?:₹|Rs\.?|INR|Rupees?)\s*[:\-]?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_AMOUNT_FALLBACK_RE = re.compile(
    r"([\d,]+(?:\.\d{1,2})?)\s*(?:/-|only)",
    re.IGNORECASE,
)

_UTR_RE = re.compile(
    r"(?:UPI\s*(?:Ref(?:erence)?\s*Id|ID|No\.?)|UTR|Transaction\s*Id|Ref\s*No\.?|Ref\s*#?)"
    r"\s*[:\-]?\s*(\d{8,16})",
    re.IGNORECASE,
)
_UTR_BARE_RE = re.compile(r"\b(\d{12})\b")

# OCR commonly misreads digits as alpha; map common confusions back.
_OCR_DIGIT_FIX = str.maketrans({
    "O": "0", "o": "0",
    "D": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "s": "5",
    "B": "8",
    "G": "6",
    "T": "7",
})

_DATE_TIME_RE = re.compile(
    r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})\s*(?:(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?))?",
)
_DATE_TEXT_RE = re.compile(
    r"(\d{1,2}\s*(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s*\d{2,4})\s*"
    r"(?:(\d{1,2}:\d{2}(?::\d{2})?(?:\s*[AaPp][Mm])?))?",
    re.IGNORECASE,
)

_PLATFORM_MAP: dict[str, list[str]] = {
    "GPAY": ["google pay", "gpay", "google pay"],
    "PHONEPE": ["phonepe", "phone pe", "phone pe"],
    "PAYTM": ["paytm", "paytm"],
    "BHIM": ["bhim"],
    "CRED": ["cred"],
    "AMAZON_PAY": ["amazon pay"],
    "FREECHARGE": ["freecharge", "free charge"],
    "MOBIKWIK": ["mobikwik"],
    "YES_BANK": ["yes bank"],
}

_PLATFORM_KEYWORDS = {kw: label for label, kws in _PLATFORM_MAP.items() for kw in kws}

_BANK_SENDER_RE = re.compile(
    r"(?:from|sender|debited from|paid by)\s*[:\-]?\s*(.{3,60})",
    re.IGNORECASE,
)
_BANK_RECEIVER_RE = re.compile(
    r"(?:to|receiver|credited to|paid to|merchant)\s*[:\-]?\s*(.{3,60})",
    re.IGNORECASE,
)
_VPA_RE = re.compile(
    r"(?:VPA|UPI\s*(?:ID|id))\s*[:\-]?\s*([\w.\-]+@[\w]+)",
    re.IGNORECASE,
)

_STATUS_SUCCESS_RE = re.compile(
    r"\b(success(?:ful)?|completed?|sent|paid|confirmed|debited)\b",
    re.IGNORECASE,
)
_STATUS_FAILURE_RE = re.compile(
    r"\b(fail(?:ed)?|declined?|rejected?|timeout|error|cancelled?)\b",
    re.IGNORECASE,
)

_PAYMENT_MODE_RE = re.compile(
    r"\b(UPI|NEFT|RTGS|IMPS|Net\s*Banking|Credit\s*Card|Debit\s*Card|Wallet)\b",
    re.IGNORECASE,
)


def parse_transaction(lines: list[str]) -> TransactionResult:
    """Parse OCR text lines into structured transaction data."""
    full_text = "\n".join(lines)
    result = TransactionResult()

    # ---- Amount ----
    amount_match = _AMOUNT_RE.search(full_text)
    if not amount_match:
        amount_match = _AMOUNT_FALLBACK_RE.search(full_text)
    if amount_match:
        raw = amount_match.group(1).replace(",", "")
        try:
            result.amount = float(raw)
        except ValueError:
            pass

    # ---- UTR / Ref ID ----
    utr_match = _UTR_RE.search(full_text)
    if utr_match:
        result.utrNumber = _sanitise_utr(utr_match.group(1))
    else:
        utr_bare = _UTR_BARE_RE.search(full_text)
        if utr_bare:
            result.utrNumber = _sanitise_utr(utr_bare.group(1))

    # ---- Date & Time ----
    date_match = _DATE_TIME_RE.search(full_text)
    if date_match:
        result.transactionDate = _normalise_date(date_match.group(1), date_match.group(2))
    else:
        date_text_match = _DATE_TEXT_RE.search(full_text)
        if date_text_match:
            result.transactionDate = _normalise_date(date_text_match.group(1), date_text_match.group(2))

    # ---- Platform ----
    lower_text = full_text.lower()
    for keyword, label in _PLATFORM_KEYWORDS.items():
        if keyword in lower_text:
            result.platform = label
            break

    # ---- Payment mode ----
    mode_match = _PAYMENT_MODE_RE.search(full_text)
    if mode_match:
        result.paymentMode = mode_match.group(1).upper().replace(" ", "_")
    else:
        if result.platform in ("NEFT", "RTGS", "IMPS"):
            result.paymentMode = result.platform
        else:
            result.paymentMode = PaymentMode.UPI.value

    # ---- Status ----
    if _STATUS_FAILURE_RE.search(full_text):
        result.status = "FAILED"
    elif _STATUS_SUCCESS_RE.search(full_text):
        result.status = "SUCCESSFUL"

    # ---- Sender / Receiver (best-effort from VPA or labelled lines) ----
    vpa_match = _VPA_RE.search(full_text)
    sender_match = _BANK_SENDER_RE.search(full_text)
    receiver_match = _BANK_RECEIVER_RE.search(full_text)

    if sender_match:
        result.senderName = _clean_name(sender_match.group(1))
    if receiver_match:
        result.receiverName = _clean_name(receiver_match.group(1))

    # If we found a VPA but no explicit sender/receiver, try to extract name before @
    if vpa_match and not result.senderName:
        vpa = vpa_match.group(1)
        result.senderName = vpa.split("@")[0].replace(".", " ").replace("-", " ").title()

    return result


def _normalise_date(date_str: str, time_str: str | None = None) -> str:
    """Attempt to parse date string into ISO 8601."""
    date_str = date_str.strip().replace(".", "/").replace("-", "/")
    formats = [
        "%d/%m/%Y %I:%M %p",
        "%d/%m/%Y %I:%M:%S %p",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
        "%d/%m/%y",
    ]
    combined = f"{date_str} {time_str}".strip() if time_str else date_str

    for fmt in formats:
        try:
            dt = datetime.strptime(combined, fmt)
            return dt.isoformat()
        except ValueError:
            continue

    return combined


def _clean_name(raw: str) -> str:
    """Strip noise characters and normalise a name extracted from OCR."""
    raw = re.sub(r"[^A-Za-z\s\-.]", " ", raw)
    raw = re.sub(r"\s+", " ", raw).strip()
    if len(raw) < 2:
        return ""
    return raw


def _sanitise_utr(raw: str) -> str:
    """Force OCR-confused alpha characters back to expected digits."""
    return raw.translate(_OCR_DIGIT_FIX)


# ---------------------------------------------------------------------------
# API endpoint
# ---------------------------------------------------------------------------

@app.post("/api/v1/parse-screenshot", response_model=TransactionResult)
async def parse_screenshot(file: UploadFile = File(...)):
    """Accept a payment-screenshot image and return extracted transaction details."""

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Uploaded file must be an image.")

    image_bytes = await file.read()
    if len(image_bytes) < 1024:
        raise HTTPException(status_code=400, detail="File too small – likely not a valid screenshot.")
    if len(image_bytes) > 20 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File exceeds 20 MB limit.")

    try:
        preprocessed = preprocess_image(image_bytes)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))

    if ocr_engine is None:
        raise HTTPException(status_code=503, detail="OCR engine not initialised yet.")

    ocr_result = ocr_engine.ocr(preprocessed, cls=True)

    if not ocr_result or not ocr_result[0]:
        raise HTTPException(status_code=422, detail="OCR returned no text – image may be blank or corrupted.")

    # Sort bounding boxes top-to-bottom then left-to-right so lines are in
    # natural reading order (PaddleOCR does NOT guarantee vertical order).
    raw_items = [item for item in ocr_result[0] if item and item[1]]
    raw_items.sort(key=lambda item: (
        int(item[0][0][1]),   # top-left y
        int(item[0][0][0]),   # top-left x
    ))

    lines = [item[1][0] for item in raw_items]
    logger.info("OCR extracted %d lines: %s", len(lines), lines)

    result = parse_transaction(lines)
    return result


# ---------------------------------------------------------------------------
# Bank reconciliation endpoints
# ---------------------------------------------------------------------------

@app.post("/api/v1/reconcile", response_model="reconciler.ReconciliationSummary")
async def reconcile_transactions(
    bank_statement: UploadFile = File(...),
    screenshots: list[UploadFile] = File(...),
):
    """Upload a bank CSV + multiple payment screenshots → get reconciliation report."""

    from reconciler import BankRow, parse_bank_csv, reconcile

    # Parse bank CSV
    if not bank_statement.filename or not bank_statement.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Bank statement must be a .csv file.")
    csv_bytes = await bank_statement.read()
    bank_rows = parse_bank_csv(csv_bytes)
    if not bank_rows:
        raise HTTPException(status_code=422, detail="Bank CSV contained no parseable rows.")

    # OCR each screenshot
    ocr_results: list[TransactionResult] = []
    if ocr_engine is None:
        raise HTTPException(status_code=503, detail="OCR engine not initialised yet.")

    for upload in screenshots:
        if not upload.content_type or not upload.content_type.startswith("image/"):
            continue
        img_bytes = await upload.read()
        if len(img_bytes) < 1024:
            continue
        try:
            preprocessed = preprocess_image(img_bytes)
        except ValueError:
            continue
        ocr_result = ocr_engine.ocr(preprocessed, cls=True)
        if not ocr_result or not ocr_result[0]:
            continue
        raw_items = [item for item in ocr_result[0] if item and item[1]]
        raw_items.sort(key=lambda item: (int(item[0][0][1]), int(item[0][0][0])))
        lines = [item[1][0] for item in raw_items]
        ocr_results.append(parse_transaction(lines))

    if not ocr_results:
        raise HTTPException(status_code=422, detail="No screenshots produced valid OCR text.")

    summary = reconcile(ocr_results, bank_rows)
    return summary


@app.get("/health")
async def health():
    return {"status": "ok", "ocr_ready": ocr_engine is not None}


# ---------------------------------------------------------------------------
# Dev entry-point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
