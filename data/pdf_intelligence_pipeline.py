"""
================================================================================
Enterprise-Level PDF Document Intelligence Pipeline
================================================================================
Author: AI-Generated | Production-Ready
Description:
    A modular, layered pipeline that extracts digital text, tables, images,
    and scanned content from complex PDFs, then prepares structured output
    for LangChain-based RAG (Retrieval-Augmented Generation) applications.

Architecture Layers:
    1. Text Extraction     → PyPDF2
    2. Table Extraction    → pdfplumber
    3. Image Extraction    → PyMuPDF (fitz)
    4. OCR Layer           → Tesseract (pytesseract)
    5. Consolidation       → Custom ContentAggregator
    6. LangChain Layer     → Document + RecursiveCharacterTextSplitter

Dependencies:
    pip install PyPDF2 pdfplumber pymupdf pytesseract langchain pillow
    System: Tesseract OCR must be installed (https://github.com/tesseract-ocr/tesseract)
================================================================================
"""

import os
import io
import json
import logging
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional

# ── PDF Libraries ──────────────────────────────────────────────────────────────
import PyPDF2
import pdfplumber
import fitz  # PyMuPDF

# ── OCR ────────────────────────────────────────────────────────────────────────
import pytesseract
from PIL import Image

# ── LangChain ──────────────────────────────────────────────────────────────────
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ── Logging Setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s"
)
logger = logging.getLogger("PDFPipeline")


# ══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class PageContent:
    """Holds all extracted content for a single PDF page."""
    page_number: int
    raw_text: str = ""
    ocr_text: str = ""
    tables: list = field(default_factory=list)       # List of List[List[str]]
    image_ocr_texts: list = field(default_factory=list)  # OCR text per image

    @property
    def effective_text(self) -> str:
        """Returns OCR text if raw text is absent, otherwise raw text."""
        return self.raw_text.strip() if self.raw_text.strip() else self.ocr_text.strip()

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class PDFExtractionResult:
    """Aggregated result across all pages of a PDF."""
    source_path: str
    metadata: dict = field(default_factory=dict)
    pages: list = field(default_factory=list)   # List[PageContent]
    total_pages: int = 0

    def to_dict(self) -> dict:
        return {
            "source_path": self.source_path,
            "metadata": self.metadata,
            "total_pages": self.total_pages,
            "pages": [p.to_dict() for p in self.pages]
        }


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 1 — TEXT EXTRACTION (PyPDF2)
# ══════════════════════════════════════════════════════════════════════════════

class TextExtractor:
    """
    Extracts digital text and document metadata using PyPDF2.
    PyPDF2 is lightweight and fast for text-layer PDFs.
    Returns empty strings for scanned/image-only PDFs (handled by OCR layer).
    """

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path

    def extract(self) -> tuple[dict, list[str]]:
        """
        Returns:
            metadata (dict): PDF document metadata (author, title, etc.)
            page_texts (list[str]): Extracted text per page (may be empty).
        """
        metadata = {}
        page_texts = []

        try:
            with open(self.pdf_path, "rb") as f:
                reader = PyPDF2.PdfReader(f)
                raw_meta = reader.metadata or {}
                metadata = {k.lstrip("/"): str(v) for k, v in raw_meta.items()}
                metadata["total_pages"] = len(reader.pages)

                for i, page in enumerate(reader.pages):
                    try:
                        text = page.extract_text() or ""
                        page_texts.append(text)
                    except Exception as e:
                        logger.warning(f"Text extraction failed on page {i+1}: {e}")
                        page_texts.append("")

            logger.info(f"[TextExtractor] Extracted text from {len(page_texts)} pages.")
        except Exception as e:
            logger.error(f"[TextExtractor] Failed to open PDF: {e}")

        return metadata, page_texts


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 2 — TABLE EXTRACTION (pdfplumber)
# ══════════════════════════════════════════════════════════════════════════════

class TableExtractor:
    """
    Extracts structured tables from PDFs using pdfplumber.
    pdfplumber uses geometric line/rect detection for table boundaries.
    Works well on digitally-created PDFs; unreliable on scanned documents.
    """

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path

    def extract(self) -> list[list]:
        """
        Returns:
            per_page_tables (list): Each element is a list of tables on that page.
                                    Each table is a list of rows (list of cell strings).
        """
        per_page_tables = []

        try:
            with pdfplumber.open(self.pdf_path) as pdf:
                for i, page in enumerate(pdf.pages):
                    try:
                        tables = page.extract_tables() or []
                        # Normalize None cells to empty strings
                        cleaned = [
                            [[cell if cell is not None else "" for cell in row] for row in table]
                            for table in tables
                        ]
                        per_page_tables.append(cleaned)
                    except Exception as e:
                        logger.warning(f"[TableExtractor] Page {i+1} table error: {e}")
                        per_page_tables.append([])

            logger.info(f"[TableExtractor] Processed {len(per_page_tables)} pages for tables.")
        except Exception as e:
            logger.error(f"[TableExtractor] Failed: {e}")

        return per_page_tables


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 3 — IMAGE EXTRACTION (PyMuPDF)
# ══════════════════════════════════════════════════════════════════════════════

class ImageExtractor:
    """
    Extracts embedded images from PDF pages using PyMuPDF (fitz).
    PyMuPDF provides low-level PDF object access, enabling reliable image
    extraction including JPEG, PNG, and raw pixel formats.
    """

    def __init__(self, pdf_path: str):
        self.pdf_path = pdf_path

    def extract(self) -> list[list[Image.Image]]:
        """
        Returns:
            per_page_images (list): Each element is a list of PIL Image objects
                                    found on that page.
        """
        per_page_images = []

        try:
            doc = fitz.open(self.pdf_path)
            for page_index in range(len(doc)):
                page_images = []
                image_list = doc[page_index].get_images(full=True)

                for img_info in image_list:
                    xref = img_info[0]
                    try:
                        base_image = doc.extract_image(xref)
                        image_bytes = base_image["image"]
                        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
                        page_images.append(pil_image)
                    except Exception as e:
                        logger.warning(f"[ImageExtractor] Image xref {xref} error: {e}")

                per_page_images.append(page_images)

            doc.close()
            logger.info(f"[ImageExtractor] Extracted images from {len(per_page_images)} pages.")
        except Exception as e:
            logger.error(f"[ImageExtractor] Failed: {e}")

        return per_page_images


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 4 — OCR LAYER (Tesseract via pytesseract)
# ══════════════════════════════════════════════════════════════════════════════

class OCRProcessor:
    """
    Applies Tesseract OCR to PIL Image objects.
    Used as a fallback when:
      - A PDF page contains no extractable text (scanned PDF).
      - Embedded images may contain relevant text (charts, diagrams, etc.)

    Tesseract accuracy depends heavily on image resolution (300 DPI+ recommended)
    and preprocessing (denoising, binarization).
    """

    def __init__(self, lang: str = "eng", config: str = "--psm 6"):
        """
        Args:
            lang: Tesseract language code (default: English).
            config: Page segmentation mode. PSM 6 = uniform block of text.
        """
        self.lang = lang
        self.config = config

    def run_ocr(self, image: Image.Image) -> str:
        """Runs OCR on a single PIL image. Returns extracted text."""
        try:
            text = pytesseract.image_to_string(image, lang=self.lang, config=self.config)
            return text.strip()
        except Exception as e:
            logger.warning(f"[OCRProcessor] OCR failed: {e}")
            return ""

    def ocr_page_as_image(self, pdf_path: str, page_number: int, dpi: int = 300) -> str:
        """
        Renders a full PDF page to an image and runs OCR on it.
        Used when PyPDF2 returns no text for a page (scanned PDF).

        Args:
            pdf_path: Path to the PDF file.
            page_number: Zero-indexed page number.
            dpi: Render resolution (300 recommended for accuracy).
        """
        try:
            doc = fitz.open(pdf_path)
            page = doc[page_number]
            mat = fitz.Matrix(dpi / 72, dpi / 72)   # Scale to target DPI
            pix = page.get_pixmap(matrix=mat, alpha=False)
            image = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            doc.close()
            return self.run_ocr(image)
        except Exception as e:
            logger.warning(f"[OCRProcessor] Page render OCR failed (page {page_number}): {e}")
            return ""


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 5 — CONTENT CONSOLIDATION
# ══════════════════════════════════════════════════════════════════════════════

class ContentAggregator:
    """
    Orchestrates all extraction layers and merges results into a unified
    PDFExtractionResult object. Applies OCR fallback logic automatically.
    """

    def __init__(self, pdf_path: str, ocr_lang: str = "eng"):
        self.pdf_path = pdf_path
        self.ocr = OCRProcessor(lang=ocr_lang)

    def aggregate(self) -> PDFExtractionResult:
        """
        Runs all extraction layers and consolidates into a PDFExtractionResult.
        """
        logger.info(f"[Aggregator] Starting pipeline for: {self.pdf_path}")

        # ── Run all layers ──
        text_extractor = TextExtractor(self.pdf_path)
        metadata, page_texts = text_extractor.extract()

        table_extractor = TableExtractor(self.pdf_path)
        per_page_tables = table_extractor.extract()

        image_extractor = ImageExtractor(self.pdf_path)
        per_page_images = image_extractor.extract()

        total_pages = metadata.get("total_pages", len(page_texts))
        result = PDFExtractionResult(
            source_path=self.pdf_path,
            metadata=metadata,
            total_pages=total_pages
        )

        # ── Per-page consolidation ──
        for i in range(total_pages):
            page_content = PageContent(page_number=i + 1)

            # Layer 1: Raw text
            raw_text = page_texts[i] if i < len(page_texts) else ""
            page_content.raw_text = raw_text

            # Layer 4: OCR fallback — if no digital text found on this page
            if not raw_text.strip():
                logger.info(f"  Page {i+1}: No digital text found. Applying full-page OCR...")
                page_content.ocr_text = self.ocr.ocr_page_as_image(self.pdf_path, i)

            # Layer 2: Tables
            page_content.tables = per_page_tables[i] if i < len(per_page_tables) else []

            # Layer 3 + 4: OCR on extracted images
            images = per_page_images[i] if i < len(per_page_images) else []
            for img in images:
                ocr_text = self.ocr.run_ocr(img)
                if ocr_text:
                    page_content.image_ocr_texts.append(ocr_text)

            result.pages.append(page_content)

        logger.info(f"[Aggregator] Pipeline complete. {total_pages} pages processed.")
        return result


# ══════════════════════════════════════════════════════════════════════════════
# LAYER 6 — LANGCHAIN PROCESSING (Documents + Chunking)
# ══════════════════════════════════════════════════════════════════════════════

class LangChainProcessor:
    """
    Converts a PDFExtractionResult into LangChain Document objects,
    then applies RecursiveCharacterTextSplitter for chunk-based RAG ingestion.

    Each chunk becomes an independently embeddable unit with source metadata,
    making it compatible with any LangChain vectorstore (FAISS, Chroma, Pinecone, etc.)
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        separators: Optional[list] = None
    ):
        """
        Args:
            chunk_size: Max characters per chunk (tune based on embedding model limits).
            chunk_overlap: Overlap to preserve context across chunk boundaries.
            separators: Custom split hierarchy. Defaults to paragraph → sentence → word.
        """
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", ". ", " ", ""]
        )

    def build_documents(self, result: PDFExtractionResult) -> list[Document]:
        """
        Converts extraction result into LangChain Documents, one per page.
        Tables are serialized to readable text. Image OCR is appended.
        """
        documents = []

        for page in result.pages:
            parts = []

            # Primary text content
            if page.effective_text:
                parts.append(page.effective_text)

            # Serialize tables to readable format
            for t_idx, table in enumerate(page.tables):
                parts.append(f"[TABLE {t_idx + 1}]")
                for row in table:
                    parts.append(" | ".join(row))

            # Append image OCR text
            for img_text in page.image_ocr_texts:
                parts.append(f"[IMAGE TEXT] {img_text}")

            full_text = "\n".join(parts).strip()
            if not full_text:
                continue  # Skip blank pages

            doc = Document(
                page_content=full_text,
                metadata={
                    "source": result.source_path,
                    "page": page.page_number,
                    "total_pages": result.total_pages,
                    **result.metadata
                }
            )
            documents.append(doc)

        logger.info(f"[LangChain] Built {len(documents)} page-level Documents.")
        return documents

    def chunk_documents(self, documents: list[Document]) -> list[Document]:
        """
        Splits page-level Documents into smaller overlapping chunks.
        Metadata (source, page number) is preserved in every chunk.
        """
        chunks = self.splitter.split_documents(documents)
        logger.info(f"[LangChain] Split into {len(chunks)} chunks.")
        return chunks


# ══════════════════════════════════════════════════════════════════════════════
# OUTPUT HANDLER
# ══════════════════════════════════════════════════════════════════════════════

class OutputHandler:
    """Handles saving pipeline results to disk."""

    @staticmethod
    def save_json(result: PDFExtractionResult, output_path: str) -> None:
        """Serializes the full extraction result to a JSON file."""
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
            logger.info(f"[OutputHandler] JSON saved to: {output_path}")
        except Exception as e:
            logger.error(f"[OutputHandler] Failed to save JSON: {e}")

    @staticmethod
    def save_chunks_json(chunks: list[Document], output_path: str) -> None:
        """Saves LangChain chunks as a JSON array for inspection or debugging."""
        try:
            serializable = [
                {"content": c.page_content, "metadata": c.metadata}
                for c in chunks
            ]
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(serializable, f, indent=2, ensure_ascii=False)
            logger.info(f"[OutputHandler] Chunks JSON saved to: {output_path}")
        except Exception as e:
            logger.error(f"[OutputHandler] Failed to save chunks: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN PIPELINE ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

class PDFIntelligencePipeline:
    """
    Top-level orchestrator that wires all layers together.
    Use this as the single entry point for the pipeline.

    Usage:
        pipeline = PDFIntelligencePipeline("document.pdf")
        chunks = pipeline.run()
        # Feed `chunks` into a vectorstore for RAG
    """

    def __init__(
        self,
        pdf_path: str,
        ocr_lang: str = "eng",
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        output_dir: Optional[str] = None
    ):
        self.pdf_path = pdf_path
        self.output_dir = output_dir
        self.aggregator = ContentAggregator(pdf_path, ocr_lang=ocr_lang)
        self.lc_processor = LangChainProcessor(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

    def run(self) -> list[Document]:
        """
        Executes the full pipeline end-to-end.

        Returns:
            List of LangChain Document chunks ready for embedding/vectorstore ingestion.
        """
        # Step 1–5: Extract and consolidate all content
        result = self.aggregator.aggregate()

        # Step 6a: Convert to LangChain Documents
        documents = self.lc_processor.build_documents(result)

        # Step 6b: Split into chunks
        chunks = self.lc_processor.chunk_documents(documents)

        # Optional: Save outputs
        if self.output_dir:
            os.makedirs(self.output_dir, exist_ok=True)
            stem = Path(self.pdf_path).stem
            OutputHandler.save_json(result, f"{self.output_dir}/{stem}_extraction.json")
            OutputHandler.save_chunks_json(chunks, f"{self.output_dir}/{stem}_chunks.json")

        return chunks


# ══════════════════════════════════════════════════════════════════════════════
# EXAMPLE MAIN EXECUTION
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import sys

    # ── Configuration ──────────────────────────────────────────────────────────
    PDF_PATH = r"d:\pdf_extraction_project\data\sample.pdf"  # ← Replace with your PDF path
    OUTPUT_DIR = "./pipeline_output" # ← Directory for JSON outputs
    OCR_LANGUAGE = "eng"             # ← Tesseract language code
    CHUNK_SIZE = 1000                # ← Characters per chunk
    CHUNK_OVERLAP = 150              # ← Overlap between chunks

    # ── Validate input ─────────────────────────────────────────────────────────
    if not os.path.exists(PDF_PATH):
        logger.error(f"PDF not found: {PDF_PATH}")
        sys.exit(1)

    # ── Run pipeline ───────────────────────────────────────────────────────────
    pipeline = PDFIntelligencePipeline(
        pdf_path=PDF_PATH,
        ocr_lang=OCR_LANGUAGE,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        output_dir=OUTPUT_DIR
    )

    chunks = pipeline.run()

    # ── Preview output ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Pipeline Complete — {len(chunks)} chunks ready for RAG")
    print(f"{'='*60}")

    for i, chunk in enumerate(chunks[:3]):   # Preview first 3 chunks
        print(f"\n── Chunk {i+1} ──")
        print(f"  Source : {chunk.metadata.get('source')}")
        print(f"  Page   : {chunk.metadata.get('page')}")
        print(f"  Length : {len(chunk.page_content)} chars")
        print(f"  Preview: {chunk.page_content[:200]}...")

    print(f"\nOutputs saved to: {OUTPUT_DIR}/")

    # ── Next step hint: feed chunks into a vectorstore ──────────────────────────
    # Example (Chroma):
    #   from langchain.vectorstores import Chroma
    #   from langchain.embeddings import OpenAIEmbeddings
    #   vectorstore = Chroma.from_documents(chunks, OpenAIEmbeddings())
    #
    # Example (FAISS):
    #   from langchain.vectorstores import FAISS
    #   vectorstore = FAISS.from_documents(chunks, OpenAIEmbeddings())
