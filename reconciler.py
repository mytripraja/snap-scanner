"""Bank-statement ↔ OCR-screenshot reconciliation engine.

Matching hierarchy (evaluated in order, first match wins):
  1. Exact UTR / Ref-ID match
  2. Exact amount + same-day match
  3. Fuzzy amount (within tolerance) + same-day match
  4. Sender/receiver VPA or name similarity (last resort)

Every transaction pair receives a confidence score (0.0 – 1.0).
"""

from __future__ import annotations

import csv
import io
import logging
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from difflib import SequenceMatcher
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field

from main import TransactionResult

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class MatchStatus(str, Enum):
    MATCHED = "MATCHED"
    UNMATCHED_OCR = "UNMATCHED_OCR"      # screenshot exists, no bank row
    UNMATCHED_BANK = "UNMATCHED_BANK"    # bank row exists, no screenshot
    AMBIGUOUS = "AMBIGUOUS"              # multiple candidates above threshold


class MatchRecord(BaseModel):
    ocr_index: int
    bank_index: int
    confidence: float = Field(ge=0.0, le=1.0)
    match_method: str
    ocr_amount: Optional[float] = None
    bank_amount: Optional[float] = None
    utr: Optional[str] = None


class ReconciliationSummary(BaseModel):
    total_ocr: int
    total_bank: int
    matched: int
    unmatched_ocr: int
    unmatched_bank: int
    ambiguous: int
    matches: list[MatchRecord]


# ---------------------------------------------------------------------------
# Bank statement row
# ---------------------------------------------------------------------------

@dataclass
class BankRow:
    """Represents a single row parsed from a bank CSV/NEFT statement."""
    index: int
    date: Optional[date] = None
    amount: Optional[float] = None
    utr: Optional[str] = None
    description: str = ""
    sender_receiver: str = ""
    raw: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Bank CSV parser
# ---------------------------------------------------------------------------

# Common Indian bank CSV header variations mapped to canonical keys.
_HEADER_MAP: dict[str, str] = {
    "date": "date",
    "txn date": "date",
    "transaction date": "date",
    "value date": "date",
    "amount": "amount",
    "txn amount": "amount",
    "transaction amount": "amount",
    "debit amount": "amount",
    "credit amount": "amount",
    "utr": "utr",
    "utr number": "utr",
    "ref no": "utr",
    "reference no": "utr",
    "transaction id": "utr",
    "ref id": "utr",
    "narration": "description",
    "description": "description",
    "remarks": "description",
    "particulars": "description",
    "sender": "sender_receiver",
    "receiver": "sender_receiver",
    "beneficiary": "sender_receiver",
    "from": "sender_receiver",
    "to": "sender_receiver",
}

_DATE_FORMATS = [
    "%d/%m/%Y",
    "%d-%m-%Y",
    "%d.%m.%Y",
    "%Y-%m-%d",
    "%m/%d/%Y",
    "%d %b %Y",
    "%d %B %Y",
]


def parse_bank_csv(file_content: str | bytes) -> list[BankRow]:
    """Parse a bank-statement CSV into a list of BankRow objects.

    Handles encoding edge cases and auto-detects the header mapping.
    """
    if isinstance(file_content, bytes):
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                file_content = file_content.decode(enc)
                break
            except UnicodeDecodeError:
                continue

    reader = csv.DictReader(io.StringIO(file_content))
    if reader.fieldnames is None:
        return []

    # Build header mapping
    col_map: dict[str, str] = {}
    for col in reader.fieldnames:
        normalised = col.strip().lower()
        if normalised in _HEADER_MAP:
            col_map[col] = _HEADER_MAP[normalised]

    rows: list[BankRow] = []
    for idx, row in enumerate(reader):
        bank_row = BankRow(
            index=idx,
            raw={k.strip(): v.strip() for k, v in row.items()},
        )

        # Amount
        amount_key = col_map.get("amount")
        if amount_key and row.get(amount_key):
            raw_amt = row[amount_key].replace(",", "").replace("₹", "").strip()
            try:
                bank_row.amount = float(raw_amt)
            except ValueError:
                pass

        # UTR
        utr_key = col_map.get("utr")
        if utr_key and row.get(utr_key):
            bank_row.utr = row[utr_key].strip()

        # Date
        date_key = col_map.get("date")
        if date_key and row.get(date_key):
            bank_row.date = _parse_date_str(row[date_key].strip())

        # Description
        desc_key = col_map.get("description")
        if desc_key and row.get(desc_key):
            bank_row.description = row[desc_key].strip()

        # Sender/receiver
        sr_key = col_map.get("sender_receiver")
        if sr_key and row.get(sr_key):
            bank_row.sender_receiver = row[sr_key].strip()

        rows.append(bank_row)

    logger.info("Parsed %d bank rows from CSV.", len(rows))
    return rows


def _parse_date_str(raw: str) -> Optional[date]:
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw, fmt).date()
        except ValueError:
            continue
    return None


# ---------------------------------------------------------------------------
# Matching engine
# ---------------------------------------------------------------------------

_AMOUNT_TOLERANCE = 0.01  # 1 % relative tolerance for fuzzy amount match
_NAME_SIMILARITY_THRESHOLD = 0.65


def reconcile(
    ocr_results: list[TransactionResult],
    bank_rows: list[BankRow],
) -> ReconciliationSummary:
    """Match OCR extractions against bank-statement rows.

    Returns a summary with per-match confidence and method used.
    """
    matched_bank_indices: set[int] = set()
    matched_ocr_indices: set[int] = set()
    matches: list[MatchRecord] = []

    # Phase 1: Exact UTR match
    utr_bank_map: dict[str, int] = {}
    for b in bank_rows:
        if b.utr:
            utr_bank_map[b.utr] = b.index

    for oi, ocr in enumerate(ocr_results):
        if not ocr.utrNumber:
            continue
        if ocr.utrNumber in utr_bank_map:
            bi = utr_bank_map[ocr.utrNumber]
            matches.append(MatchRecord(
                ocr_index=oi,
                bank_index=bi,
                confidence=1.0,
                match_method="utr_exact",
                ocr_amount=ocr.amount,
                bank_amount=bank_rows[bi].amount,
                utr=ocr.utrNumber,
            ))
            matched_bank_indices.add(bi)
            matched_ocr_indices.add(oi)

    # Phase 2: Exact amount + same-day
    for oi, ocr in enumerate(ocr_results):
        if oi in matched_ocr_indices:
            continue
        if ocr.amount is None:
            continue
        ocr_date = _ocr_date_to_date(ocr.transactionDate)

        for bi, bank in enumerate(bank_rows):
            if bi in matched_bank_indices:
                continue
            if bank.amount is None:
                continue
            if abs(ocr.amount - bank.amount) < 0.001:
                if ocr_date and bank.date and ocr_date == bank.date:
                    matches.append(MatchRecord(
                        ocr_index=oi,
                        bank_index=bi,
                        confidence=0.92,
                        match_method="amount_date_exact",
                        ocr_amount=ocr.amount,
                        bank_amount=bank.amount,
                    ))
                    matched_bank_indices.add(bi)
                    matched_ocr_indices.add(oi)
                    break

    # Phase 3: Fuzzy amount (within 1 %) + same-day
    for oi, ocr in enumerate(ocr_results):
        if oi in matched_ocr_indices:
            continue
        if ocr.amount is None:
            continue
        ocr_date = _ocr_date_to_date(ocr.transactionDate)

        candidates: list[tuple[int, float]] = []
        for bi, bank in enumerate(bank_rows):
            if bi in matched_bank_indices:
                continue
            if bank.amount is None or bank.amount == 0:
                continue
            rel_diff = abs(ocr.amount - bank.amount) / max(bank.amount, 0.01)
            if rel_diff <= _AMOUNT_TOLERANCE:
                if ocr_date and bank.date and ocr_date == bank.date:
                    candidates.append((bi, 1.0 - rel_diff))

        if len(candidates) == 1:
            bi, conf = candidates[0]
            matches.append(MatchRecord(
                ocr_index=oi,
                bank_index=bi,
                confidence=round(conf * 0.88, 2),
                match_method="amount_date_fuzzy",
                ocr_amount=ocr.amount,
                bank_amount=bank_rows[bi].amount,
            ))
            matched_bank_indices.add(bi)
            matched_ocr_indices.add(oi)
        elif len(candidates) > 1:
            # Ambiguous – pick best but flag
            candidates.sort(key=lambda c: c[1], reverse=True)
            bi, conf = candidates[0]
            matches.append(MatchRecord(
                ocr_index=oi,
                bank_index=bi,
                confidence=round(conf * 0.70, 2),
                match_method="amount_date_fuzzy_ambiguous",
                ocr_amount=ocr.amount,
                bank_amount=bank_rows[bi].amount,
            ))
            matched_bank_indices.add(bi)
            matched_ocr_indices.add(oi)

    # Phase 4: Sender/receiver name similarity (last resort)
    for oi, ocr in enumerate(ocr_results):
        if oi in matched_ocr_indices:
            continue
        ocr_name = ocr.senderName or ocr.receiverName or ""
        if not ocr_name:
            continue

        best_bi: Optional[int] = None
        best_sim = 0.0
        for bi, bank in enumerate(bank_rows):
            if bi in matched_bank_indices:
                continue
            if not bank.sender_receiver:
                continue
            sim = SequenceMatcher(None, ocr_name.lower(), bank.sender_receiver.lower()).ratio()
            if sim > best_sim:
                best_sim = sim
                best_bi = bi

        if best_bi is not None and best_sim >= _NAME_SIMILARITY_THRESHOLD:
            matches.append(MatchRecord(
                ocr_index=oi,
                bank_index=best_bi,
                confidence=round(best_sim * 0.75, 2),
                match_method="name_similarity",
                ocr_amount=ocr.amount,
                bank_amount=bank_rows[best_bi].amount,
            ))
            matched_bank_indices.add(best_bi)
            matched_ocr_indices.add(oi)

    # Build summary
    return ReconciliationSummary(
        total_ocr=len(ocr_results),
        total_bank=len(bank_rows),
        matched=len(matches),
        unmatched_ocr=len(ocr_results) - len(matched_ocr_indices),
        unmatched_bank=len(bank_rows) - len(matched_bank_indices),
        ambiguous=sum(1 for m in matches if m.match_method.endswith("ambiguous")),
        matches=matches,
    )


def _ocr_date_to_date(iso_str: Optional[str]) -> Optional[date]:
    """Convert an ISO 8601 string to a date object, tolerating partial strings."""
    if not iso_str:
        return None
    try:
        return datetime.fromisoformat(iso_str).date()
    except (ValueError, TypeError):
        pass
    # Try date-only portion
    try:
        return date.fromisoformat(iso_str[:10])
    except (ValueError, TypeError):
        return None
