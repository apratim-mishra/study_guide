import json
from pathlib import Path
from typing import Optional

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak


class PDFPackager:
    """Create a simple study pack PDF from generated assets.

    Inputs are paths to JSON/MD files created by other modules. This module
    intentionally keeps formatting minimal and robust.
    """

    def __init__(self, output_dir: str = "data/study_guides"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.styles = getSampleStyleSheet()

    def _read_json(self, path: Optional[str]) -> Optional[dict]:
        if not path:
            return None
        p = Path(path)
        if not p.exists():
            return None
        try:
            with open(p, "r") as f:
                return json.load(f)
        except Exception:
            return None

    def _read_text(self, path: Optional[str]) -> Optional[str]:
        if not path:
            return None
        p = Path(path)
        if not p.exists():
            return None
        try:
            return p.read_text(encoding="utf-8")
        except Exception:
            return None

    def create_study_pack(
        self,
        output_filename: str = "study_pack.pdf",
        study_guide_json: Optional[str] = None,
        flashcards_json: Optional[str] = None,
        qa_results_json: Optional[str] = None,
    ) -> str:
        """Compose a single PDF containing summary, key Q&A and flashcards.

        - study_guide_json: path to JSON produced by StudyGuideBuilder.save_study_guide
        - flashcards_json: path to flashcards JSON produced by FlashcardMaker.save_flashcard_deck
        - qa_results_json: path to session JSON produced by QueryRAG.save_qa_session
        """
        elements = []
        doc = SimpleDocTemplate(
            str(self.output_dir / output_filename),
            pagesize=LETTER,
            leftMargin=0.8 * inch,
            rightMargin=0.8 * inch,
            topMargin=0.8 * inch,
            bottomMargin=0.8 * inch,
            title="Study Pack",
        )

        h1 = self.styles["Heading1"]
        h2 = self.styles["Heading2"]
        body = self.styles["BodyText"]

        # Study guide
        sg = self._read_json(study_guide_json)
        elements.append(Paragraph("Study Pack", h1))
        elements.append(Spacer(1, 0.2 * inch))

        if sg:
            summary = sg.get("summary", "")
            elements.append(Paragraph("Summary", h2))
            for para in summary.split("\n\n"):
                if para.strip():
                    elements.append(Paragraph(para.strip(), body))
                    elements.append(Spacer(1, 0.1 * inch))

            study_questions = sg.get("study_questions", [])
            if study_questions:
                elements.append(Spacer(1, 0.2 * inch))
                elements.append(Paragraph("Study Questions", h2))
                for i, qa in enumerate(study_questions, 1):
                    elements.append(Paragraph(f"Q{i}: {qa.get('question','')}", body))
                    elements.append(Paragraph(f"A{i}: {qa.get('answer','')}", body))
                    elements.append(Spacer(1, 0.1 * inch))

        # Flashcards
        fc = self._read_json(flashcards_json)
        if fc and fc.get("flashcards"):
            elements.append(PageBreak())
            elements.append(Paragraph("Flashcards", h2))
            for i, card in enumerate(fc["flashcards"], 1):
                elements.append(Paragraph(f"Card {i} - Front: {card.get('front','')}", body))
                elements.append(Paragraph(f"Back: {card.get('back','')}", body))
                elements.append(Spacer(1, 0.1 * inch))

        # QA results
        qa = self._read_json(qa_results_json)
        if qa and isinstance(qa, list) and qa:
            elements.append(PageBreak())
            elements.append(Paragraph("Q&A Session", h2))
            for i, item in enumerate(qa, 1):
                q = item.get("question", "")
                a = item.get("answer", "")
                elements.append(Paragraph(f"Q{i}: {q}", body))
                elements.append(Paragraph(f"A{i}: {a}", body))
                elements.append(Spacer(1, 0.1 * inch))

        doc.build(elements)
        return str(self.output_dir / output_filename)


