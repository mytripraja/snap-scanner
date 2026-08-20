import io

import cv2
import numpy as np
import pytest


@pytest.fixture
def gpay_screenshot_bytes() -> bytes:
    """Synthetic GPay-style screenshot rendered to an in-memory PNG."""
    img = np.zeros((900, 400, 3), dtype=np.uint8)
    img[:] = (255, 255, 255)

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

    y = 40
    for line in lines:
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        y += 35

    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.fixture
def phonepe_screenshot_bytes() -> bytes:
    """PhonePe-style with purple-ish gradient background."""
    img = np.zeros((900, 400, 3), dtype=np.uint8)
    for row in range(900):
        img[row, :] = (180, 50, 80)  # BGR purple

    lines = [
        "PhonePe",
        "Completed",
        "Rs. 2300.50",
        "UTR 987654321012",
        "Paid to Merchant Store",
    ]
    y = 40
    for line in lines:
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += 40

    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.fixture
def neft_screenshot_bytes() -> bytes:
    """Bank NEFT transfer screenshot."""
    img = np.zeros((800, 400, 3), dtype=np.uint8)
    img[:] = (255, 255, 255)

    lines = [
        "NEFT Transfer Successful",
        "Amount: INR 15000",
        "Transaction Id: 123456789012",
        "From: SBI Savings",
        "To: HDFC Current",
        "15/07/2025 10:45:30",
    ]
    y = 40
    for line in lines:
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
        y += 35

    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.fixture
def paytm_screenshot_bytes() -> bytes:
    """Paytm-style with gradient background."""
    img = np.zeros((900, 400, 3), dtype=np.uint8)
    for row in range(900):
        blue_val = int(200 + 55 * (row / 900))
        img[row, :] = (blue_val, 80, 20)  # BGR dark blue gradient

    lines = [
        "Paytm",
        "Payment of Rs 899 sent successfully",
        "UPI Ref No. 667788990011",
        "To: electric@paytm",
    ]
    y = 40
    for line in lines:
        cv2.putText(img, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        y += 40

    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()


@pytest.fixture
def blank_image_bytes() -> bytes:
    """Completely black image – should return no OCR text."""
    img = np.zeros((800, 400, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".png", img)
    return buf.tobytes()
