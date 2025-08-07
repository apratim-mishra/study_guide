
import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate


load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FlashcardMaker:
    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.1):
        """Initialize the flashcard maker with OpenAI LLM"""
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        self.flashcard_prompt = PromptTemplate(
            input_variables=["content", "num_cards"],
            template="""You are an expert educator. Create {num_cards} flashcards from the following educational content. Each flashcard should test a key concept or important fact.

Content:
{content}

Create exactly {num_cards} flashcards. For each flashcard:
- The front should be a clear, concise question or prompt
- The back should be a brief, accurate answer
- Focus on the most important concepts

Format your response as:
CARD 1:
Front: [Question or prompt]
Back: [Answer]

CARD 2:
Front: [Question or prompt]
Back: [Answer]

Continue this pattern for all cards."""
        )
        
        self.concept_prompt = PromptTemplate(
            input_variables=["content"],
            template="""Extract the 10 most important concepts or terms from the following content that would make good flashcards.

Content:
{content}

For each concept, provide:
1. The term or concept name
2. A clear, concise definition or explanation

Format:
1. [Term]: [Definition]
2. [Term]: [Definition]
...and so on"""
        )
    
    def generate_flashcards(self, content: str, num_cards: int = 10) -> List[Dict[str, str]]:
        """Generate flashcards from content"""
        try:
            chain = self.flashcard_prompt | self.llm

            response_msg = chain.invoke({"content": content[:8000], "num_cards": num_cards})
            response = getattr(response_msg, "content", str(response_msg))

            # Parse flashcards
            flashcards = []
            cards = response.split('CARD')[1:]  # Skip the first empty split
            
            for card in cards:
                lines = card.strip().split('\n')
                front = ""
                back = ""
                
                for line in lines:
                    if line.startswith('Front:'):
                        front = line.replace('Front:', '').strip()
                    elif line.startswith('Back:'):
                        back = line.replace('Back:', '').strip()
                
                if front and back:
                    flashcards.append({
                        "front": front,
                        "back": back,
                        "difficulty": "medium"  # Default difficulty
                    })
            
            logger.info(f"Generated {len(flashcards)} flashcards")
            return flashcards
            
        except Exception as e:
            logger.error(f"Failed to generate flashcards: {e}")
            return []
    
    def generate_concept_cards(self, content: str) -> List[Dict[str, str]]:
        """Generate flashcards for key concepts"""
        try:

            chain = self.concept_prompt | self.llm

            response_msg = chain.invoke({"content": content[:8000]})
            response = getattr(response_msg, "content", str(response_msg))
            
            # Parse concepts
            flashcards = []
            lines = response.strip().split('\n')
            
            for line in lines:
                if '. ' in line and ':' in line:
                    # Split on first colon to separate term from definition
                    parts = line.split(':', 1)
                    if len(parts) == 2:
                        # Remove the number prefix
                        term = parts[0].split('. ', 1)[-1].strip()
                        definition = parts[1].strip()
                        
                        flashcards.append({
                            "front": f"Define: {term}",
                            "back": definition,
                            "type": "concept",
                            "difficulty": "easy"
                        })
            
            logger.info(f"Generated {len(flashcards)} concept flashcards")
            return flashcards
            
        except Exception as e:
            logger.error(f"Failed to generate concept cards: {e}")
            return []
    
    def create_flashcard_deck(self, transcript_text: str = "", pdf_text: str = "", 
                            num_cards: int = 10) -> Dict:
        """Create a complete flashcard deck from multiple sources"""
        # Combine content
        combined_content = ""
        if transcript_text:
            combined_content += f"VIDEO CONTENT:\n{transcript_text}\n\n"
        if pdf_text:
            combined_content += f"DOCUMENT CONTENT:\n{pdf_text}\n\n"
        
        if not combined_content:
            logger.error("No content provided for flashcards")
            return {}
        
        logger.info("Creating flashcard deck...")
        
        # Generate different types of flashcards
        general_cards = self.generate_flashcards(combined_content, num_cards)
        concept_cards = self.generate_concept_cards(combined_content)
        
        # Combine all cards
        all_cards = general_cards + concept_cards
        
        deck = {
            "total_cards": len(all_cards),
            "flashcards": all_cards,
            "metadata": {
                "general_cards": len(general_cards),
                "concept_cards": len(concept_cards),
                "sources": {
                    "has_transcript": bool(transcript_text),
                    "has_pdf": bool(pdf_text)
                }
            }
        }
        
        logger.info(f"Created deck with {len(all_cards)} flashcards")
        return deck
    
    def save_flashcard_deck(self, deck: Dict, filename: str = "flashcards") -> str:
        """Save flashcard deck to file"""
        output_dir = Path("data/flashcards")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON
        json_path = output_dir / f"{filename}.json"
        with open(json_path, 'w') as f:
            json.dump(deck, f, indent=2)
        
        # Save as Anki-compatible format (TSV)
        tsv_path = output_dir / f"{filename}.tsv"
        with open(tsv_path, 'w') as f:
            for card in deck.get("flashcards", []):
                # Tab-separated for Anki import
                f.write(f"{card['front']}\t{card['back']}\n")
        
        logger.info(f"Flashcard deck saved to {json_path}")
        return str(json_path)
    
    def export_to_markdown(self, deck: Dict, filename: str = "flashcards") -> str:
        """Export flashcards as markdown for easy viewing"""
        output_dir = Path("data/flashcards")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        md_path = output_dir / f"{filename}.md"
        with open(md_path, 'w') as f:
            f.write("# Flashcard Deck\n\n")
            f.write(f"Total Cards: {deck.get('total_cards', 0)}\n\n")
            
            for i, card in enumerate(deck.get("flashcards", []), 1):
                f.write(f"## Card {i}\n\n")
                f.write(f"**Front:** {card['front']}\n\n")
                f.write(f"**Back:** {card['back']}\n\n")
                f.write("---\n\n")
        
        return str(md_path)

if __name__ == "__main__":
    # Test the flashcard maker
    maker = FlashcardMaker()
    
    # Sample content
    sample_content = """
    Machine learning is a subset of artificial intelligence that enables systems to learn 
    and improve from experience without being explicitly programmed. Key concepts include 
    supervised learning, unsupervised learning, and reinforcement learning.
    """
    
    # Create flashcard deck
    deck = maker.create_flashcard_deck(transcript_text=sample_content, num_cards=5)
    
    # Save deck
    if deck:
        output = maker.save_flashcard_deck(deck, "test_deck")
        print(f"Flashcard deck saved to: {output}")
        print(f"Total cards created: {deck['total_cards']}")