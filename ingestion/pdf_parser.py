import os
import logging
import json
from pathlib import Path
import fitz  # PyMuPDF
import re


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PDFParser:
    def __init__(self, output_dir: str = "data/pdf"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def extract_text(self, pdf_path: str):

        try:
            logger.info(f"Parsing {pdf_path}")
            with fitz.open(pdf_path) as doc:
                total_pages = doc.page_count
                all_text = []
                pages_data = []

                for page_num, page in enumerate(doc, start=1):
                    page_text = page.get_text()
                    page_text = re.sub(r'\s+', ' ', page_text).strip()

                    if page_text:
                        pages_data.append({
                            "page_number": page_num,
                            "text": page_text
                        })
                        all_text.append(page_text)

            full_text = "\n\n".join(all_text).strip()
            word_count = len(full_text.split())

            result = {
                "filename": Path(pdf_path).name,
                "total_pages": total_pages,
                "text": full_text,
                "pages": pages_data,
                "word_count": word_count
            }
            logger.info(f"PDF parsed: {len(pages_data)} pages, {word_count} words")
            return result
            
        except Exception as e:
            logger.error(f"PDF parsing failed: {str(e)}")
            return None
        
    def extract_with_structure(self, pdf_path: str) -> dict:
        """Extract text with basic structure detection"""
        try:
            result = self.extract_text(pdf_path)
            if not result:
                return None
            
            text = result["text"]
            
            # Simple structure detection
            lines = text.split('\n')
            structured_content = {
                "headings": [],
                "paragraphs": [],
                "bullet_points": []
            }
            
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                
                # Detect headings (lines that are short and often capitalized)
                if len(line) < 100 and (line.isupper() or line.istitle()):
                    structured_content["headings"].append(line)
                
                # Detect bullet points
                elif line.startswith(('•', '-', '*', '◦')) or re.match(r'^\d+\.', line):
                    structured_content["bullet_points"].append(line)
                
                # Everything else as paragraphs
                elif len(line) > 20:  # Filter out very short lines
                    structured_content["paragraphs"].append(line)
            
            result["structured_content"] = structured_content
            return result
            
        except Exception as e:
            logger.error(f"Structure extraction failed: {str(e)}")
            return None
    
    def save_parsed_content(self, parsed_data: dict, filename: str) -> str:
        """Save parsed PDF content"""
        base_path = self.output_dir / filename
        
        # Save as JSON
        json_path = f"{base_path}.json"
        with open(json_path, 'w') as f:
            json.dump(parsed_data, f, indent=2)
        
        # Save as plain text
        txt_path = f"{base_path}.txt"
        with open(txt_path, 'w') as f:
            f.write(parsed_data["text"])
        
        logger.info(f"Saved parsed content: {txt_path}")
        return txt_path
    
if __name__ == "__main__":
    parser = PDFParser()
    test_pdf = "data/sample_slide_deck.pdf"

    if Path("data/sample_slide_deck.pdf").exists():
        result = parser.extract_text("data/sample_slide_deck.pdf")

        if result:
            print(f"PDF: {result['filename']}")
            print(f"Pages: {result['total_pages']}")
            print(f"Words: {result['word_count']}")
            print(f"Text preview: {result['text'][:200]}...")
            
            # Save parsed content
            output_path = parser.save_parsed_content(result, "sample_parsed")
            print(f"Saved to: {output_path}")
            
            # Test structure extraction
            structured = parser.extract_with_structure(test_pdf)
            if structured:
                print(f"\nStructure detected:")
                print(f"Headings: {len(structured['structured_content']['headings'])}")
                print(f"Paragraphs: {len(structured['structured_content']['paragraphs'])}")
                print(f"Bullet points: {len(structured['structured_content']['bullet_points'])}")
        else:
            print("PDF parsing failed")
    else:
        print(f"PDF file not found: {test_pdf}")