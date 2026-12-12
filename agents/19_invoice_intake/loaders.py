"""Input loaders for agent #19: turn a file into invoice text.

Three formats, one contract: `load_invoice(path)` returns a
`LoadedInvoice` (text + where it came from) or raises `LoadError` with a
reason the CLI can print. Everything these functions return is still
UNTRUSTED input; they only change its container.

No OCR. A PDF without a text layer (a scan, a photo printed to PDF) is
refused with a message that says so, rather than handed to the model as
an empty page. Agent #01 shows the vision route if you need it.
"""

from __future__ import annotations

import codecs
import html as html_entities
import re
from dataclasses import dataclass, field
from email import message_from_bytes
from email.message import Message
from io import BytesIO
from pathlib import Path

SUPPORTED_SUFFIXES = (".txt", ".pdf", ".eml")
MAX_FILE_BYTES = 10 * 1024 * 1024  # refuse, never truncate
MIN_PDF_TEXT_CHARS = 40  # below this a PDF has no usable text layer

_PAGE_MARKER = "--- PAGE {n} ---"
_ATTACHMENT_MARKER = "--- ATTACHMENT: {name} ---"
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_HTML_DROP_RE = re.compile(r"<(style|script)\b.*?</\1\s*>", re.IGNORECASE | re.DOTALL)
_WS_RUNS_RE = re.compile(r"[ \t]+")


class LoadError(Exception):
    """The file could not be turned into invoice text. The message says
    why in terms a finance user can act on."""


@dataclass
class LoadedInvoice:
    text: str
    source_name: str
    kind: str  # 'txt' / 'pdf' / 'eml'
    attachments_used: list[str]
    # Attachments that exist but could not be read (a scanned PDF next
    # to a readable body): reported, not fatal.
    skipped_attachments: list[str] = field(default_factory=list)


def decode_text(data: bytes, charset: str | None = None) -> str:
    """BOM-aware and lenient. UTF-8-with-BOM and UTF-16 (either byte
    order, with BOM) are recognised first; otherwise `charset` is used,
    and an unknown or mistyped charset falls back to UTF-8. Undecodable
    bytes are replaced, never raised: this is untrusted input."""
    if data.startswith(codecs.BOM_UTF8):
        return data[len(codecs.BOM_UTF8) :].decode("utf-8", errors="replace")
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode(charset or "utf-8", errors="replace")
    except LookupError:
        return data.decode("utf-8", errors="replace")


def load_invoice(path: str | Path) -> LoadedInvoice:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise LoadError(
            f"{path.name}: unsupported file type {suffix or '(none)'}. "
            f"Expected one of {', '.join(SUPPORTED_SUFFIXES)}."
        )
    try:
        size = path.stat().st_size
    except OSError as exc:
        raise LoadError(f"cannot read {path}: {exc}") from exc
    if size > MAX_FILE_BYTES:  # checked before a single byte is read
        raise LoadError(
            f"{path.name}: {size} bytes exceeds the {MAX_FILE_BYTES}-byte cap. "
            "Refusing rather than truncating."
        )
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise LoadError(f"cannot read {path}: {exc}") from exc
    if suffix == ".txt":
        return LoadedInvoice(
            text=decode_text(data),
            source_name=path.name,
            kind="txt",
            attachments_used=[],
        )
    if suffix == ".pdf":
        return LoadedInvoice(
            text=pdf_bytes_to_text(data, path.name),
            source_name=path.name,
            kind="pdf",
            attachments_used=[],
        )
    return _load_eml(data, path.name)


# --- PDF ---------------------------------------------------------------------


def pdf_bytes_to_text(data: bytes, name: str) -> str:
    """Text layer of every page, joined with page markers (same shape as
    agent #02). Encrypted, malformed and text-less PDFs are refused."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise LoadError("pypdf is not installed. Run `uv sync` at the workspace root.") from exc
    try:
        reader = PdfReader(BytesIO(data))
        if reader.is_encrypted:
            raise LoadError(f"{name}: the PDF is encrypted; remove the password first.")
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except LoadError:
        raise
    except Exception as exc:
        # pypdf raises a long tail of exception types on hostile input
        # (IndexError, AttributeError, RecursionError, struct.error ...).
        # Any of them means "not a readable PDF" to the user.
        raise LoadError(f"{name}: not a readable PDF ({type(exc).__name__}: {exc})") from exc
    if sum(len(p) for p in pages) < MIN_PDF_TEXT_CHARS:
        raise LoadError(
            f"{name}: the PDF has no usable text layer (a scan or an image printed to "
            "PDF). This agent has no OCR; see the README for the vision route."
        )
    return "\n\n".join(
        f"{_PAGE_MARKER.format(n=i)}\n{text}" for i, text in enumerate(pages, start=1)
    )


# --- EML ---------------------------------------------------------------------


def _load_eml(data: bytes, name: str) -> LoadedInvoice:
    """Body text (plain preferred, crude HTML fallback) plus every text or
    PDF attachment, each under a marker. Image attachments are listed in
    the error when nothing else is usable, since that is the common
    'photo of an invoice' case this agent cannot read."""
    message = message_from_bytes(data)
    body = _eml_body(message)
    attachment_texts: list[str] = []
    attachments_used: list[str] = []
    skipped: list[str] = []
    image_attachments: list[str] = []

    for part in message.walk():
        if part.get_content_maintype() == "multipart":
            continue
        filename = part.get_filename() or ""
        content_type = part.get_content_type()
        # A PDF is an attachment whatever its disposition says: an inline
        # PDF without a filename is still the invoice.
        is_attachment = (
            part.get_content_disposition() == "attachment"
            or bool(filename)
            or content_type == "application/pdf"
        )
        if not is_attachment:
            continue
        payload = part.get_payload(decode=True) or b""
        lower = filename.lower()
        if content_type == "application/pdf" or lower.endswith(".pdf"):
            label = filename or "attachment.pdf"
            try:
                pdf_text = pdf_bytes_to_text(payload, label)
            except LoadError as exc:
                skipped.append(str(exc))  # e.g. a scanned PDF; the rest may still be readable
                continue
            attachment_texts.append(f"{_ATTACHMENT_MARKER.format(name=label)}\n{pdf_text}")
            attachments_used.append(label)
        elif content_type == "text/plain" or lower.endswith(".txt"):
            label = filename or "attachment.txt"
            attachment_texts.append(
                f"{_ATTACHMENT_MARKER.format(name=label)}\n"
                f"{decode_text(payload, part.get_content_charset())}"
            )
            attachments_used.append(label)
        elif content_type.startswith("image/"):
            image_attachments.append(filename or content_type)

    if not body.strip() and not attachment_texts:
        reasons = skipped + (
            [f"image attachments cannot be read ({', '.join(image_attachments)}); no OCR"]
            if image_attachments
            else []
        )
        detail = f" {'; '.join(reasons)}" if reasons else ""
        raise LoadError(f"{name}: no text body and no readable text or PDF attachment.{detail}")

    parts = ([body.strip()] if body.strip() else []) + attachment_texts
    return LoadedInvoice(
        text="\n\n".join(parts),
        source_name=name,
        kind="eml",
        attachments_used=attachments_used,
        skipped_attachments=skipped,
    )


def _eml_body(message: Message) -> str:
    plain: list[str] = []
    html_parts: list[str] = []
    for part in message.walk():
        if part.get_content_maintype() == "multipart":
            continue
        if part.get_content_disposition() == "attachment" or part.get_filename():
            continue
        if part.get_content_type() == "application/pdf":
            continue  # handled as an attachment by the caller
        payload = part.get_payload(decode=True)
        if payload is None:
            continue
        text = decode_text(payload, part.get_content_charset())
        if part.get_content_type() == "text/plain":
            plain.append(text)
        elif part.get_content_type() == "text/html":
            html_parts.append(text)
    if plain:
        return "\n".join(plain)
    if html_parts:
        # Crude on purpose: style/script blocks dropped, tags out,
        # entities unescaped, whitespace collapsed. Good enough for an
        # email body; the invoice itself is usually the attachment.
        stripped = _HTML_TAG_RE.sub(" ", _HTML_DROP_RE.sub(" ", "\n".join(html_parts)))
        stripped = html_entities.unescape(stripped)
        return "\n".join(_WS_RUNS_RE.sub(" ", line).strip() for line in stripped.splitlines())
    return ""
