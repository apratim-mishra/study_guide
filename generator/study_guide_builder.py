# generator/study_guide_builder.py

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

class StudyGuideBuilder:
    def __init__(self, model_name: str = "gpt-4o-mini", temperature: float = 0.3):
        """Initialize the study guide builder with OpenAI LLM"""
        self.llm = ChatOpenAI(
            model=model_name,
            temperature=temperature,
            openai_api_key=os.getenv("OPENAI_API_KEY")
        )
        
        # Prompt templates
        self.summary_prompt = PromptTemplate(
            input_variables=["content"],
            template="""You are an expert educational content creator. Based on the following content from a video transcript and/or PDF document, create a comprehensive study guide.

Content:
{content}

Please provide:
1. A concise executive summary (2-3 paragraphs)
2. Key concepts and main ideas (as bullet points)
3. Important definitions or terminology
4. Key takeaways and learning objectives

Format your response in a clear, structured manner suitable for studying."""
        )
        
        self.questions_prompt = PromptTemplate(
            input_variables=["content"],
            template="""Based on the following educational content, generate 5 important questions that a student should be able to answer after studying this material.

Content:
{content}

Generate 5 thoughtful questions that test understanding of the key concepts. For each question, also provide a brief answer based on the content.

Format:
Q1: [Question]
A1: [Answer]

Q2: [Question]
A2: [Answer]

And so on..."""
        )
        
    def generate_summary(self, content: str) -> str:
        """Generate a summary of the content"""
        try:
            chain = self.summary_prompt | self.llm
            response = chain.invoke({"content": content[:8000]})  # Limit content length
            summary = response.content
            return summary
        except Exception as e:
            logger.error(f"Failed to generate summary: {e}")
            return ""
    
    def generate_study_questions(self, content: str) -> List[Dict[str, str]]:
        """Generate study questions from content"""
        try:
            chain = self.questions_prompt | self.llm
            response = chain.invoke({"content": content[:8000]})
            questions_text = response.content
            
            # Parse Q&A pairs
            questions = []
            lines = questions_text.strip().split('\n')
            current_q = ""
            current_a = ""
            
            for line in lines:
                if line.startswith('Q') and ':' in line:
                    if current_q and current_a:
                        questions.append({"question": current_q, "answer": current_a})
                    current_q = line.split(':', 1)[1].strip()
                    current_a = ""
                elif line.startswith('A') and ':' in line:
                    current_a = line.split(':', 1)[1].strip()
            
            # Add the last pair
            if current_q and current_a:
                questions.append({"question": current_q, "answer": current_a})
            
            return questions
        except Exception as e:
            logger.error(f"Failed to generate questions: {e}")
            return []
    
    def build_study_guide(self, transcript_text: str = "", pdf_text: str = "") -> Dict:
        """Build a complete study guide from transcript and/or PDF text"""
        # Combine content
        combined_content = ""
        if transcript_text:
            combined_content += f"VIDEO TRANSCRIPT:\n{transcript_text}\n\n"
        if pdf_text:
            combined_content += f"DOCUMENT CONTENT:\n{pdf_text}\n\n"
        
        if not combined_content:
            logger.error("No content provided for study guide")
            return {}
        
        logger.info("Generating study guide...")
        
        # Generate components
        summary = self.generate_summary(combined_content)
        questions = self.generate_study_questions(combined_content)
        
        study_guide = {
            "summary": summary,
            "study_questions": questions,
            "source_lengths": {
                "transcript_chars": len(transcript_text),
                "pdf_chars": len(pdf_text)
            }
        }
        
        logger.info("Study guide generation complete")
        return study_guide
    
    def save_study_guide(self, study_guide: Dict, filename: str = "study_guide") -> str:
        """Save study guide to file"""
        output_dir = Path("data/study_guides")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        output_path = output_dir / f"{filename}.json"
        with open(output_path, 'w') as f:
            json.dump(study_guide, f, indent=2)
        
        # Also save as markdown
        md_path = output_dir / f"{filename}.md"
        with open(md_path, 'w') as f:
            f.write("# Study Guide\n\n")
            f.write("## Summary\n\n")
            f.write(study_guide.get("summary", "") + "\n\n")
            f.write("## Study Questions\n\n")
            for i, qa in enumerate(study_guide.get("study_questions", []), 1):
                f.write(f"**Q{i}:** {qa['question']}\n\n")
                f.write(f"**A{i}:** {qa['answer']}\n\n")
        
        logger.info(f"Study guide saved to {output_path}")
        return str(output_path)

if __name__ == "__main__":
    # Test the study guide builder
    builder = StudyGuideBuilder()
    
    # Load sample content
    sample_transcript = "This is a sample transcript about machine learning..."
    sample_pdf = "Chapter 1: Introduction to Neural Networks..."
    
    # Generate study guide
    guide = builder.build_study_guide(sample_transcript, sample_pdf)
    
    # Save it
    if guide:
        output = builder.save_study_guide(guide, "test_guide")
        print(f"Study guide saved to: {output}")