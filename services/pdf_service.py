from pathlib import Path

import pymupdf


class PDFProcessingError(ValueError):
    """Raised when a PDF cannot be read or contains no selectable text."""


def extract_all_pages_from_pdf(file_path: str | Path) -> list[tuple[int, str]]:
    try:
        pdf_bytes = Path(file_path).read_bytes()
    except OSError as error:
        raise PDFProcessingError(
            "This PDF could not be read from storage. Please upload it again."
        ) from error

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except (RuntimeError, ValueError) as error:
        raise PDFProcessingError(
            "This PDF is corrupted or could not be opened. Please try another file."
        ) from error

    try:
        if not document.is_pdf:
            raise PDFProcessingError("The uploaded file is not a valid PDF.")
        if document.page_count == 0:
            raise PDFProcessingError("This PDF is empty and does not contain any pages.")

        page_text = [
            (page_number, page.get_text("text").strip())
            for page_number, page in enumerate(document, start=1)
        ]
    except PDFProcessingError:
        raise
    except (OSError, RuntimeError, ValueError) as error:
        raise PDFProcessingError(
            "This PDF is corrupted or could not be read. Please try another file."
        ) from error
    finally:
        document.close()

    if not any(text for _, text in page_text):
        raise PDFProcessingError(
            "No selectable text was found. This may be a scanned PDF; "
            "please upload a text-based PDF."
        )

    return page_text


def extract_pages_from_pdf(file_path: str | Path) -> list[tuple[int, str]]:
    return [
        (page_number, text)
        for page_number, text in extract_all_pages_from_pdf(file_path)
        if text
    ]


def extract_text_from_pdf(file_path: str | Path) -> str:
    return "\n\n".join(text for _, text in extract_pages_from_pdf(file_path))
