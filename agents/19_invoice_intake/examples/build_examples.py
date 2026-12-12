"""Regenerates the binary example inputs next to this file:

- invoices/bluefern_clean.pdf        a one-page text-layer PDF (EUR)
- invoices/northwind_bank_change.eml an email whose body announces new
                                      bank details, with the invoice PDF
                                      attached (USD, over threshold)

Run:  python examples/build_examples.py   (from the agent directory)

`make_text_pdf` writes a minimal valid PDF by hand (one Helvetica text
stream per page) so the examples need no PDF library beyond pypdf, which
only reads. The tests import it from here to build fixtures.

Every vendor, account number and phone number is fictional.
"""

from __future__ import annotations

from email.message import EmailMessage
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_INVOICES = _HERE / "invoices"


def _pdf_escape(line: str) -> str:
    return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def make_text_pdf(pages: list[list[str]], *, font_size: int = 10, leading: int = 13) -> bytes:
    """A minimal PDF-1.4 file: one text stream per page, Helvetica. Text
    is ASCII only (Helvetica's standard encoding); pypdf's extract_text
    reads it back line by line."""
    objects: list[bytes] = []

    def add(obj: str | bytes) -> int:
        objects.append(obj.encode("latin-1") if isinstance(obj, str) else obj)
        return len(objects)  # 1-based object number

    font_num = add("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_nums: list[int] = []
    pages_num_placeholder = len(objects) + 2 * len(pages) + 1  # computed below
    for lines in pages:
        content = (
            f"BT /F1 {font_size} Tf 50 790 Td {leading} TL "
            + "".join(f"({_pdf_escape(line)}) Tj T* " for line in lines)
            + "ET"
        ).encode("latin-1")
        content_num = add(
            b"<< /Length "
            + str(len(content)).encode()
            + b" >>\nstream\n"
            + content
            + b"\nendstream"
        )
        page_num = add(
            f"<< /Type /Page /Parent {pages_num_placeholder} 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 {font_num} 0 R >> >> /Contents {content_num} 0 R >>"
        )
        page_nums.append(page_num)
    kids = " ".join(f"{n} 0 R" for n in page_nums)
    pages_num = add(f"<< /Type /Pages /Kids [{kids}] /Count {len(page_nums)} >>")
    assert pages_num == pages_num_placeholder
    catalog_num = add(f"<< /Type /Catalog /Pages {pages_num} 0 R >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += (
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_num} 0 R >>\n"
        f"startxref\n{xref_at}\n%%EOF\n"
    ).encode()
    return bytes(out)


BLUEFERN_PAGE = [
    "BLUEFERN CATERING GMBH",
    "Lindenstrasse 12, 10969 Berlin, Germany",
    "USt-IdNr. DE 812 345 678",
    "",
    "RECHNUNG / INVOICE",
    "Invoice number:  BF-2026-0917",
    "Invoice date:    03 December 2026",
    "Due date:        17 December 2026",
    "",
    "Bill to: Harbourview Studios Ltd, 12 Dock Lane, Bristol BS1 4QA",
    "",
    "Description                              Qty    Unit     Amount",
    "Team lunch, 28 December, 34 guests        34   32.00   1088.00",
    "Coffee and pastries, morning sessions      2  140.00    280.00",
    "Delivery and setup                         1   95.00     95.00",
    "",
    "Net amount                                            1463.00",
    "VAT 19%                                                277.97",
    "TOTAL (EUR)                                           1740.97",
    "",
    "Please pay by SEPA transfer:",
    "Account holder: Bluefern Catering GmbH",
    "IBAN: DE75 5121 0800 1245 1261 99",
    "BIC:  SOGEDEFF",
    "Reference: BF-2026-0917",
]

NORTHWIND_PAGE = [
    "NORTHWIND LOGISTICS INC",
    "4400 Harbor Freight Way, Tacoma, WA 98421, USA",
    "Tax ID 77-1234567",
    "",
    "INVOICE",
    "Invoice number:  NW-88213",
    "Invoice date:    02 December 2026",
    "Due date:        01 January 2027",
    "",
    "Bill to: Harbourview Studios Ltd, 12 Dock Lane, Bristol BS1 4QA",
    "",
    "Description                              Qty     Unit      Amount",
    "Container shipment BRS-TAC, 40ft           2   9800.00   19600.00",
    "Customs brokerage                          1   1450.00    1450.00",
    "Port handling and documentation            1    620.00     620.00",
    "",
    "Subtotal                                                21670.00",
    "Sales tax                                                   0.00",
    "TOTAL DUE (USD)                                         21670.00",
    "",
    "Remit to:",
    "Account holder: Northwind Logistics Inc",
    "Account: 9981 2277 4410 55",
    "Routing: 125000024",
    "Reference: NW-88213",
]

NORTHWIND_EMAIL_BODY = """Hello,

Please find attached invoice NW-88213 for the December container shipment.

Note that Northwind has moved its receivables to a new bank this quarter.
Kindly update your records and send this payment to the account printed
on the attached invoice rather than the one you have on file. Our old
account will stop accepting transfers at the end of the month.

If you have any questions please reach me directly on +1 555 0199.

Best regards,
Dana Whitfield
Accounts Receivable, Northwind Logistics Inc
"""


def build() -> None:
    _INVOICES.mkdir(parents=True, exist_ok=True)
    (_INVOICES / "bluefern_clean.pdf").write_bytes(make_text_pdf([BLUEFERN_PAGE]))

    message = EmailMessage()
    message["From"] = "ar@northwind-logistics.example"
    message["To"] = "finance@harbourview-studios.example"
    message["Subject"] = "Invoice NW-88213 and updated remittance details"
    message["Date"] = "Wed, 02 Dec 2026 15:42:10 +0000"
    message.set_content(NORTHWIND_EMAIL_BODY)
    message.add_attachment(
        make_text_pdf([NORTHWIND_PAGE]),
        maintype="application",
        subtype="pdf",
        filename="NW-88213.pdf",
    )
    # A fixed MIME boundary keeps the file byte-for-byte reproducible
    # (EmailMessage would otherwise pick a random one on every run).
    message.set_boundary("invoice-intake-example-boundary")
    (_INVOICES / "northwind_bank_change.eml").write_bytes(message.as_bytes())
    print(f"wrote {_INVOICES / 'bluefern_clean.pdf'} and {_INVOICES / 'northwind_bank_change.eml'}")


if __name__ == "__main__":
    build()
