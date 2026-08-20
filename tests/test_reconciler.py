"""Tests for the bank-statement reconciliation engine."""

from __future__ import annotations

from datetime import date

import pytest

from main import TransactionResult
from reconciler import (
    BankRow,
    MatchStatus,
    ReconciliationSummary,
    parse_bank_csv,
    reconcile,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SAMPLE_CSV = """\
Date,Description,Amount,UTR,Sender/Receiver
12/08/2025,Google Pay UPI,-1500.00,524810123456,Amit Sharma
15/07/2025,NEFT Transfer,-15000.00,123456789012,HDFC Current
12/08/2025,PhonePe UPI,-800.00,111122223333,Merchant Store
20/08/2025,IMPS Transfer,-450.00,999988887777,John Doe
"""

SAMPLE_CSV_INR_FORMAT = """\
Txn Date,Narration,Debit Amount,Credit Amount,UTR Number
01/01/2026,ATM Withdrawal,2000.00,,UTR0001234567
02/01/2026,Credit from employer,,50000.00,UTR0009876543
"""


@pytest.fixture
def gpay_ocr_result() -> TransactionResult:
    return TransactionResult(
        amount=1500.0,
        status="SUCCESSFUL",
        utrNumber="524810123456",
        platform="GPAY",
        paymentMode="UPI",
        senderName="Rahul Kumar",
        receiverName="Amit Sharma",
        transactionDate="2025-08-12T14:30:00",
    )


@pytest.fixture
def neft_ocr_result() -> TransactionResult:
    return TransactionResult(
        amount=15000.0,
        status="SUCCESSFUL",
        utrNumber="123456789012",
        platform="NEFT",
        paymentMode="NEFT",
        senderName="SBI Savings",
        receiverName="HDFC Current",
        transactionDate="2025-07-15T10:45:30",
    )


@pytest.fixture
def phonepe_ocr_result() -> TransactionResult:
    return TransactionResult(
        amount=2300.50,
        status="SUCCESSFUL",
        utrNumber="999988887777",
        platform="PHONEPE",
        paymentMode="UPI",
        transactionDate="2025-08-20T09:00:00",
    )


@pytest.fixture
def unmatched_ocr_result() -> TransactionResult:
    return TransactionResult(
        amount=9999.99,
        status="SUCCESSFUL",
        utrNumber="000000000000",
        platform="GPAY",
        paymentMode="UPI",
        transactionDate="2025-12-25T00:00:00",
    )


# ---------------------------------------------------------------------------
# CSV parsing
# ---------------------------------------------------------------------------

class TestParseBankCSV:
    def test_parses_rows(self):
        rows = parse_bank_csv(SAMPLE_CSV)
        assert len(rows) == 4

    def test_extracts_amount(self):
        rows = parse_bank_csv(SAMPLE_CSV)
        assert rows[0].amount == -1500.0

    def test_extracts_utr(self):
        rows = parse_bank_csv(SAMPLE_CSV)
        assert rows[0].utr == "524810123456"

    def test_extracts_date(self):
        rows = parse_bank_csv(SAMPLE_CSV)
        assert rows[0].date == date(2025, 8, 12)

    def test_extracts_description(self):
        rows = parse_bank_csv(SAMPLE_CSV)
        assert "Google Pay" in rows[0].description

    def test_extracts_sender_receiver(self):
        rows = parse_bank_csv(SAMPLE_CSV)
        assert rows[0].sender_receiver == "Amit Sharma"

    def test_inr_debit_credit_format(self):
        rows = parse_bank_csv(SAMPLE_CSV_INR_FORMAT)
        assert len(rows) == 2
        assert rows[0].amount == 2000.0
        assert rows[1].amount == 50000.0

    def test_empty_csv(self):
        rows = parse_bank_csv("")
        assert rows == []

    def test_bytes_input(self):
        rows = parse_bank_csv(SAMPLE_CSV.encode("utf-8"))
        assert len(rows) == 4

    def test_handles_bom(self):
        csv_with_bom = "\ufeff" + SAMPLE_CSV
        rows = parse_bank_csv(csv_with_bom.encode("utf-8"))
        assert len(rows) == 4


# ---------------------------------------------------------------------------
# Reconciliation engine
# ---------------------------------------------------------------------------

class TestReconcile:
    def test_exact_utr_match(self, gpay_ocr_result):
        rows = parse_bank_csv(SAMPLE_CSV)
        summary = reconcile([gpay_ocr_result], rows)

        assert summary.matched == 1
        assert summary.unmatched_ocr == 0
        assert summary.matches[0].match_method == "utr_exact"
        assert summary.matches[0].confidence == 1.0

    def test_amount_date_match(self, neft_ocr_result):
        rows = parse_bank_csv(SAMPLE_CSV)
        summary = reconcile([neft_ocr_result], rows)

        assert summary.matched == 1
        assert summary.matches[0].match_method == "utr_exact"
        assert summary.matches[0].confidence == 1.0

    def test_unmatched_ocr(self, unmatched_ocr_result):
        rows = parse_bank_csv(SAMPLE_CSV)
        summary = reconcile([unmatched_ocr_result], rows)

        assert summary.matched == 0
        assert summary.unmatched_ocr == 1
        assert summary.unmatched_bank == 4

    def test_multiple_ocr_vs_bank(self, gpay_ocr_result, neft_ocr_result):
        rows = parse_bank_csv(SAMPLE_CSV)
        summary = reconcile([gpay_ocr_result, neft_ocr_result], rows)

        assert summary.matched == 2
        assert summary.unmatched_ocr == 0
        assert summary.unmatched_bank == 2  # PhonePe + IMPS remain

    def test_no_bank_rows(self, gpay_ocr_result):
        summary = reconcile([gpay_ocr_result], [])
        assert summary.total_bank == 0
        assert summary.unmatched_ocr == 1
        assert summary.matched == 0

    def test_no_ocr_results(self):
        rows = parse_bank_csv(SAMPLE_CSV)
        summary = reconcile([], rows)
        assert summary.total_ocr == 0
        assert summary.unmatched_bank == 4
        assert summary.matched == 0

    def test_summary_totals(self, gpay_ocr_result, phonepe_ocr_result, unmatched_ocr_result):
        rows = parse_bank_csv(SAMPLE_CSV)
        summary = reconcile([gpay_ocr_result, phonepe_ocr_result, unmatched_ocr_result], rows)

        assert summary.total_ocr == 3
        assert summary.total_bank == 4
        assert summary.matched + summary.unmatched_ocr == 3
        assert summary.matched + summary.unmatched_bank == 4

    def test_match_record_fields(self, gpay_ocr_result):
        rows = parse_bank_csv(SAMPLE_CSV)
        summary = reconcile([gpay_ocr_result], rows)
        m = summary.matches[0]

        assert m.ocr_index == 0
        assert m.bank_index == 0
        assert m.utr == "524810123456"
        assert m.ocr_amount == 1500.0
        assert m.bank_amount == -1500.0
