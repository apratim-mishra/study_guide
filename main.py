import os
# Prevent OpenMP duplicate runtime aborts when libraries like PyMuPDF, Whisper/Torch, and FAISS are used together
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import json
import logging
from pathlib import Path
from dotenv import load_dotenv

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from ingestion.youtube_downloader import YoutubeDownloader
from ingestion.audio_transcriber import AudioTranscriber
from ingestion.pdf_parser import PDFParser
from generator.study_guide_builder import StudyGuideBuilder
from generator.flashcard_maker import FlashcardMaker
from qa.embed_store import EmbedStore
from qa.query_rag import QueryRAG
from export.pdf_packager import PDFPackager

load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


class TutorAssistant:
    def __init__(self):
        """Initialize all components of the tutor assistant"""
        self.youtube_downloader = YoutubeDownloader()
        self.audio_transcriber = AudioTranscriber()
        self.pdf_parser = PDFParser()
        self.study_guide_builder = StudyGuideBuilder()
        self.flashcard_maker = FlashcardMaker()
        self.rag_system = QueryRAG()
        self.pdf_packager = PDFPackager()
        
        logger.info("Tutor Assistant initialized")
    
    def process_youtube_video(self, url: str, video_name: str = None) -> dict:
        """Process a YouTube video: download and transcribe"""
        logger.info(f"Processing YouTube video: {url}")
        
        # Download audio
        audio_path = self.youtube_downloader.download(url, video_name)
        if not audio_path:
            logger.error("Failed to download video")
            return {}
        
        # Transcribe audio
        transcription = self.audio_transcriber.transcribe(audio_path)
        if not transcription:
            logger.error("Failed to transcribe audio")
            return {}
        
        # Save transcription
        transcript_name = video_name or "video_transcript"
        transcript_path = self.audio_transcriber.save_transcription(
            transcription, 
            transcript_name
        )
        
        return {
            "audio_path": audio_path,
            "transcript_path": transcript_path,
            "transcript_text": transcription["text"]
        }
    
    def process_pdf(self, pdf_path: str) -> dict:
        """Process a PDF document"""
        logger.info(f"Processing PDF: {pdf_path}")
        
        # Extract text with structure
        pdf_data = self.pdf_parser.extract_with_structure(pdf_path)
        if not pdf_data:
            logger.error("Failed to parse PDF")
            return {}
        
        # Save parsed content
        pdf_name = Path(pdf_path).stem
        output_path = self.pdf_parser.save_parsed_content(pdf_data, pdf_name)
        
        return {
            "pdf_path": pdf_path,
            "parsed_path": output_path,
            "pdf_text": pdf_data["text"],
            "page_count": pdf_data["total_pages"]
        }
    
    def load_questions(self, questions_path: str = "data/questions.csv") -> list:
        """Load user questions from CSV"""
        questions = []
        
        if Path(questions_path).exists():
            import csv
            with open(questions_path, 'r') as f:
                reader = csv.reader(f)
                for row in reader:
                    if row:  # Skip empty rows
                        questions.append(row[0])  # Assume first column is the question
        
        logger.info(f"Loaded {len(questions)} questions")
        return questions
    
    def generate_study_materials(self, transcript_text: str = "", pdf_text: str = "") -> dict:
        """Generate complete study materials"""
        logger.info("Generating study materials...")
        
        results = {}
        
        # Generate study guide
        study_guide = self.study_guide_builder.build_study_guide(
            transcript_text, 
            pdf_text
        )
        if study_guide:
            guide_path = self.study_guide_builder.save_study_guide(
                study_guide, 
                "complete_guide"
            )
            results["study_guide"] = guide_path
        
        # Generate flashcards
        flashcard_deck = self.flashcard_maker.create_flashcard_deck(
            transcript_text, 
            pdf_text,
            num_cards=15
        )
        if flashcard_deck:
            deck_path = self.flashcard_maker.save_flashcard_deck(
                flashcard_deck, 
                "complete_deck"
            )
            self.flashcard_maker.export_to_markdown(flashcard_deck, "complete_deck")
            results["flashcards"] = deck_path
            results["total_flashcards"] = flashcard_deck["total_cards"]
        
        return results
    
    def setup_qa_system(self, transcript_path: str = None, pdf_path: str = None) -> bool:
        """Setup the Q&A system with knowledge base"""
        logger.info("Setting up Q&A system...")
        
        # Build knowledge base
        success = self.rag_system.build_knowledge_base(
            transcript_path,
            pdf_path,
            store_name="tutor_kb"
        )
        
        if success:
            logger.info("Q&A system ready")
        else:
            logger.error("Failed to setup Q&A system")
        
        return success
    
    def answer_questions(self, questions: list) -> list:
        """Answer a list of questions"""
        logger.info(f"Answering {len(questions)} questions...")
        
        answers = []
        for question in questions:
            result = self.rag_system.query(question)
            answers.append(result)
            logger.info(f"Q: {question[:50]}...")
            logger.info(f"A: {result['answer'][:100]}...")
        
        # Save Q&A session
        self.rag_system.save_qa_session(answers, "qa_results")
        
        return answers
    
    def run_complete_pipeline(self, youtube_url: str = None, pdf_path: str = None,
                            questions_path: str = "data/questions.csv"):
        """Run the complete tutoring pipeline"""
        logger.info("=== Starting Complete Tutoring Pipeline ===")
        
        transcript_text = ""
        pdf_text = ""
        transcript_path = None
        pdf_parsed_path = None
        
        # Process YouTube video if provided
        if youtube_url:
            video_result = self.process_youtube_video(youtube_url, "lecture_video")
            if video_result:
                transcript_text = video_result.get("transcript_text", "")
                transcript_path = video_result.get("transcript_path")
        
        # Process PDF if provided
        if pdf_path and Path(pdf_path).exists():
            pdf_result = self.process_pdf(pdf_path)
            if pdf_result:
                pdf_text = pdf_result.get("pdf_text", "")
                pdf_parsed_path = pdf_result.get("parsed_path")
        
        # Generate study materials
        if transcript_text or pdf_text:
            study_materials = self.generate_study_materials(transcript_text, pdf_text)
            logger.info(f"Study materials generated: {study_materials}")
        
        # Setup Q&A system
        if transcript_path or pdf_parsed_path:
            qa_ready = self.setup_qa_system(transcript_path, pdf_parsed_path)
            
            if qa_ready:
                # Load and answer user questions
                questions = self.load_questions(questions_path)
                if questions:
                    answers = self.answer_questions(questions)
                    logger.info(f"Answered {len(answers)} questions")
                
                # Interactive Q&A demo
                demo_questions = [
                    "What are the main topics covered?",
                    "Can you summarize the key concepts?",
                    "What should I focus on for studying?"
                ]
                
                logger.info("\n=== Demo Q&A ===")
                for q in demo_questions:
                    result = self.rag_system.query(q)
                    print(f"\nQ: {q}")
                    print(f"A: {result['answer']}")

                # Export study pack PDF (basic)
                try:
                    pack_path = self.pdf_packager.create_study_pack(
                        output_filename="study_pack.pdf",
                        study_guide_json="data/study_guides/complete_guide.json",
                        flashcards_json="data/flashcards/complete_deck.json",
                        qa_results_json="data/qa_sessions/qa_results.json",
                    )
                    logger.info(f"Study pack PDF exported: {pack_path}")
                except Exception as e:
                    logger.error(f"Failed to export study pack PDF: {e}")
        
        logger.info("=== Pipeline Complete ===")

def main():
    """Main entry point"""
    tutor = TutorAssistant()
    
    # Example usage - modify these paths as needed
    youtube_url = None  # Set to actual YouTube URL
    pdf_path = "data/sample_slide_deck.pdf"  # Path to your PDF
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        if sys.argv[1].startswith("http"):
            youtube_url = sys.argv[1]
        else:
            pdf_path = sys.argv[1]
    
    # Run based on available inputs
    if youtube_url or (pdf_path and Path(pdf_path).exists()):
        tutor.run_complete_pipeline(
            youtube_url=youtube_url,
            pdf_path=pdf_path
        )
    else:
        # Demo mode with sample content
        logger.info("Running in demo mode with sample content...")
        
        sample_transcript = """
        Welcome to this lecture on machine learning fundamentals. 
        Today we'll cover supervised learning, unsupervised learning, 
        and reinforcement learning. These are the three main paradigms 
        of machine learning that form the foundation of AI systems.
        """
        
        sample_pdf = """
        Chapter 1: Introduction to Neural Networks
        Neural networks are computing systems inspired by biological neural networks.
        They consist of layers of interconnected nodes or neurons.
        Key components include input layer, hidden layers, and output layer.
        """
        
        # Generate study materials from sample
        logger.info("Generating study materials from sample content...")
        study_guide = tutor.study_guide_builder.build_study_guide(
            sample_transcript, 
            sample_pdf
        )
        
        if study_guide:
            print("\n=== Study Guide Summary ===")
            print(study_guide.get("summary", "")[:500])
        
        # Generate flashcards
        deck = tutor.flashcard_maker.create_flashcard_deck(
            sample_transcript,
            sample_pdf,
            num_cards=5
        )
        
        if deck:
            print(f"\n=== Generated {deck['total_cards']} Flashcards ===")
            for i, card in enumerate(deck["flashcards"][:3], 1):
                print(f"Card {i}:")
                print(f"  Front: {card['front']}")
                print(f"  Back: {card['back']}")
        
        # Demo Q&A
        print("\n=== Q&A Demo ===")
        result = tutor.rag_system.answer_from_sources(
            "What are the types of machine learning?",
            transcript_text=sample_transcript,
            pdf_text=sample_pdf
        )
        print(f"Q: {result['question']}")
        print(f"A: {result['answer']}")

if __name__ == "__main__":
    main()