"""Comprehensive test suite for snap-scanner OCR parsing pipeline.

Tests cover:
  1. Regex parser – amount, UTR, date, platform, status, names
  2. UTR sanitisation (OCR digit-confusion fix)
  3. OpenCV preprocessing – resize, padding, gradient fallback
  4. API endpoint integration (requires running OCR engine – skipped if unavailable)
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest

from main import (
    TransactionResult,
    _sanitise_utr,
    _normalise_date,
    _clean_name,
    parse_transaction,
    preprocess_image,
    _resize_with_padding,
)


# ======================================================================
# 1.  Regex parsing – parse_transaction()
# ======================================================================

class TestParseTransaction:
    """Pure-regex tests on synthetic OCR line lists."""

    def test_gpay_full_parse(self):
        lines = [
            "Google Pay",
            "Payment Successful",
            "Rs. 1500/-",
            "UPI Ref ID 524810123456",
            "From: Rahul Kumar",
            "To: Amit Sharma",
            "12/08/2025 14:30:00",
            "VPA rahul.kumar@okaxis",
        ]
        result = parse_transaction(lines)

        assert result.amount == 1500.0
        assert result.status == "SUCCESSFUL"
        assert result.utrNumber == "524810123456"
        assert result.platform == "GPAY"
        assert result.paymentMode == "UPI"
        assert "Rahul" in result.senderName
        assert "Amit" in result.receiverName
        assert "2025-08-12" in result.transactionDate

    def test_phonepe_parse(self):
        lines = [
            "PhonePe",
            "Completed",
            "Rs. 2300.50",
            "UTR 987654321012",
            "Paid to Merchant Store",
        ]
        result = parse_transaction(lines)

        assert result.amount == 2300.50
        assert result.status == "SUCCESSFUL"
        assert result.utrNumber == "987654321012"
        assert result.platform == "PHONEPE"

    def test_neft_parse(self):
        lines = [
            "NEFT Transfer Successful",
            "Amount: INR 15000",
            "Transaction Id 123456789012",
            "From: SBI Savings",
            "To: HDFC Current",
            "15/07/2025 10:45:30",
        ]
        result = parse_transaction(lines)

        assert result.amount == 15000.0
        assert result.utrNumber == "123456789012"
        assert result.paymentMode == "NEFT"
        assert result.status == "SUCCESSFUL"

    def test_imps_parse(self):
        lines = [
            "IMPS Sent",
            "Rs. 450",
            "Ref No. 112233445566",
            "22/03/2026",
        ]
        result = parse_transaction(lines)

        assert result.amount == 450.0
        assert result.utrNumber == "112233445566"
        assert result.paymentMode == "IMPS"

    def test_failed_transaction(self):
        lines = [
            "Google Pay",
            "Payment Failed",
            "Rs. 500",
            "UPI Ref ID 999988887777",
        ]
        result = parse_transaction(lines)
        assert result.status == "FAILED"

    def test_amount_with_commas(self):
        lines = ["Rs. 1,25,000", "UTR 334455667788"]
        result = parse_transaction(lines)
        assert result.amount == 125000.0

    def test_rupees_prefix(self):
        lines = ["Rupees 750 only"]
        result = parse_transaction(lines)
        assert result.amount == 750.0

    def test_inr_prefix(self):
        lines = ["INR 3200"]
        result = parse_transaction(lines)
        assert result.amount == 3200.0

    def test_amount_fallback_dash(self):
        lines = ["500/-"]
        result = parse_transaction(lines)
        assert result.amount == 500.0

    def test_date_text_format(self):
        lines = ["12 Jan 2025 09:15 AM", "Rs. 100"]
        result = parse_transaction(lines)
        assert result.transactionDate is not None
        assert "2025-01-12" in result.transactionDate

    def test_bhim_platform(self):
        lines = ["BHIM UPI", "Rs. 200", "Successful"]
        result = parse_transaction(lines)
        assert result.platform == "BHIM"

    def test_paytm_platform(self):
        lines = ["Paytm", "Rs. 899", "Completed"]
        result = parse_transaction(lines)
        assert result.platform == "PAYTM"

    def test_cred_platform(self):
        lines = ["CRED", "Rs. 1200", "Sent"]
        result = parse_transaction(lines)
        assert result.platform == "CRED"

    def test_empty_lines(self):
        result = parse_transaction([])
        assert result.amount is None
        assert result.utrNumber is None
        assert result.status is None

    def test_vpa_sender_fallback(self):
        lines = ["VPA john.doe@upi", "Rs. 300"]
        result = parse_transaction(lines)
        assert result.senderName is not None
        assert "John" in result.senderName


# ======================================================================
# 2.  UTR sanitisation
# ======================================================================

class TestSanitiseUTR:
    """OCR commonly confuses digits with alpha characters."""

    def test_clean_digits(self):
        assert _sanitise_utr("524810123456") == "524810123456"

    def test_o_to_zero(self):
        assert _sanitise_utr("52481O123456") == "524810123456"

    def test_uppercase_o(self):
        assert _sanitise_utr("OOOOOOOOOOOO") == "000000000000"

    def test_l_to_one(self):
        assert _sanitise_utr("11I1l111I1l11") == "111111111111"

    def test_d_to_zero(self):
        assert _sanitise_utr("1234D6789012") == "123406789012"

    def test_mixed_confusions(self):
        assert _sanitise_utr("OB1DG7S3IT56") == "081067531756"


# ======================================================================
# 3.  Date normalisation
# ======================================================================

class TestNormaliseDate:
    def test_slash_format_with_time(self):
        result = _normalise_date("12/08/2025", "14:30:00")
        assert result == "2025-08-12T14:30:00"

    def test_dash_format(self):
        result = _normalise_date("05-03-2024", "09:15 AM")
        assert result == "2024-03-05T09:15:00"

    def test_dot_format(self):
        result = _normalise_date("22.11.2023", None)
        assert result == "2023-11-22T00:00:00"

    def test_unparseable(self):
        result = _normalise_date("yesterday", None)
        assert result == "yesterday"


# ======================================================================
# 4.  Name cleaning
# ======================================================================

class TestCleanName:
    def test_normal_name(self):
        assert _clean_name("Rahul Kumar") == "Rahul Kumar"

    def test_strip_noise(self):
        assert _clean_name("Amit/Sharma!") == "Amit Sharma"

    def test_short_string(self):
        assert _clean_name("X") == ""

    def test_preserves_hyphen(self):
        assert _clean_name("Priya Singh-Patel") == "Priya Singh-Patel"


# ======================================================================
# 5.  OpenCV preprocessing
# ======================================================================

class TestPreprocessing:
    def test_resize_with_padding_preserves_shape(self):
        img = np.random.randint(0, 255, (600, 300, 3), dtype=np.uint8)
        result = _resize_with_padding(img, 800, 1024)
        assert result.shape == (1024, 800, 3)

    def test_resize_with_padding_square_input(self):
        img = np.zeros((500, 500, 3), dtype=np.uint8)
        result = _resize_with_padding(img, 800, 1024)
        assert result.shape == (1024, 800, 3)

    def test_preprocess_image_returns_2d(self):
        img = np.ones((800, 400, 3), dtype=np.uint8) * 200
        _, buf = cv2.imencode(".png", img)
        result = preprocess_image(buf.tobytes())
        assert result.ndim == 2  # grayscale/single-channel

    def test_preprocess_image_invalid_bytes(self):
        with pytest.raises(ValueError, match="Could not decode"):
            preprocess_image(b"not an image")

    def test_gradient_background_fallback(self):
        """A dark gradient image should fall back to denoised grayscale."""
        img = np.zeros((900, 400, 3), dtype=np.uint8)
        for row in range(900):
            img[row, :] = (int(180 + 75 * (row / 900)), 30, 60)
        _, buf = cv2.imencode(".png", img)
        result = preprocess_image(buf.tobytes())
        # Should be single-channel (could be binary or grayscale)
        assert result.ndim == 2


# ======================================================================
# 6.  API endpoint integration (mocked OCR)
# ======================================================================

class TestAPIEndpoint:
    """Integration tests that exercise the HTTP layer.

    These tests monkey-patch the global ``ocr_engine`` so that no
    PaddleOCR model download is required at test time.
    """

    @pytest.fixture(autouse=True)
    def _patch_ocr(self, monkeypatch):
        """Replace the global OCR engine with a lightweight mock."""
        import main

        class _FakeOCR:
            def ocr(self, img, cls=True):
                # Return a single "line" containing a known transaction
                return [[
                    [[10, 10], [200, 10], [200, 30], [10, 30]],
                    ("Rs. 500 UPI Ref ID 123456789012 Successful Google Pay", 0.99),
                ]]

        monkeypatch.setattr(main, "ocr_engine", _FakeOCR())

    @pytest.mark.asyncio
    async def test_parse_endpoint_returns_200(self, gpay_screenshot_bytes):
        from httpx import ASGITransport, AsyncClient
        from main import app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/parse-screenshot",
                files={"file": ("test.png", gpay_screenshot_bytes, "image/png")},
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["amount"] == 500.0
        assert body["utrNumber"] == "123456789012"
        assert body["status"] == "SUCCESSFUL"
        assert body["platform"] == "GPAY"

    @pytest.mark.asyncio
    async def test_rejects_non_image(self):
        from httpx import ASGITransport, AsyncClient
        from main import app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/parse-screenshot",
                files={"file": ("test.txt", b"hello", "text/plain")},
            )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_rejects_tiny_file(self):
        from httpx import ASGITransport, AsyncClient
        from main import app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/api/v1/parse-screenshot",
                files={"file": ("tiny.png", b"xx", "image/png")},
            )
        assert resp.status_code == 400

    @pytest.mark.asyncio
    async def test_health_endpoint(self):
        from httpx import ASGITransport, AsyncClient
        from main import app

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"
