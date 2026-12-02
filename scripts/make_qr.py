"""Make the taste-test QR code: APP_URL + ?start=taste-test -> assets/qr-taste-test.png (for the slides).

Usage: python scripts/make_qr.py
"""
import sys
from pathlib import Path

import qrcode

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

if not config.APP_URL:
    sys.exit("APP_URL is not set in src/config.py yet.")
url = f"{config.APP_URL.rstrip('/')}/?{config.TASTE_TEST_PARAM}"
out = ROOT / "assets" / "qr-taste-test.png"
out.parent.mkdir(exist_ok=True)
qr = qrcode.QRCode(error_correction=qrcode.constants.ERROR_CORRECT_M, box_size=20, border=4)
qr.add_data(url)
qr.make(fit=True)
qr.make_image(fill_color="black", back_color="white").save(out)
print(f"{out.relative_to(ROOT)} -> {url}")
