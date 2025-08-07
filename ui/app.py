# ui/app.py

import streamlit as st
import sys
import os
from pathlib import Path

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ingestion.youtube_downloader import YoutubeDownloader
from ingestion.audio_transcriber import AudioTranscriber
from ingestion.pdf_parser import PDFParser
from generator.study_guide_builder import StudyGuideBuilder
from generator.flashcard_maker import FlashcardMaker
from qa.query_rag import QueryRAG

from dotenv import load_dotenv
load_dotenv()

# Page config
st.set_page_config(
    page_title="AI Tutor Assistant",
    page_icon="🎓",
    layout="wide"
)

# Initialize session state
if 'rag_system' not in st.session_state:
    st.session_state.rag_system = QueryRAG()
if 'transcript_text' not in st.session_state:
    st.session_state.transcript_text = ""
if 'pdf_text' not in st.session_state:
    st.session_state.pdf_text = ""
if 'qa_history' not in st.session_state:
    st.session_state.qa_history = []

# Header
st.title("🎓 AI Tutor Assistant")
st.markdown("Generate personalized study materials from YouTube videos and PDFs")

# Sidebar for inputs
with st.sidebar:
    st.header("📚 Input Sources")
    
    # YouTube input
    st.subheader("🎥 YouTube Video")
    youtube_url = st.text_input("Enter YouTube URL:", placeholder="https://youtube.com/watch?v=...")
    
    if st.button("Process Video", type="primary"):
        if youtube_url:
            with st.spinner("Downloading and transcribing video..."):
                try:
                    downloader = YoutubeDownloader()
                    transcriber = AudioTranscriber()
                    
                    # Download
                    audio_path = downloader.download(youtube_url, "temp_video")
                    
                    if audio_path:
                        # Transcribe
                        transcription = transcriber.transcribe(audio_path)
                        if transcription:
                            st.session_state.transcript_text = transcription["text"]
                            st.success("Video processed successfully!")
                        else:
                            st.error("Transcription failed")
                    else:
                        st.error("Download failed")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # PDF input
    st.subheader("📄 PDF Document")
    uploaded_file = st.file_uploader("Upload PDF", type=['pdf'])
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        temp_pdf = Path("temp_upload.pdf")
        with open(temp_pdf, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if st.button("Process PDF"):
            with st.spinner("Parsing PDF..."):
                try:
                    parser = PDFParser()
                    pdf_data = parser.extract_text(str(temp_pdf))
                    if pdf_data:
                        st.session_state.pdf_text = pdf_data["text"]
                        st.success(f"PDF processed: {pdf_data['total_pages']} pages")
                    else:
                        st.error("PDF parsing failed")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Show current content status
    st.divider()
    st.subheader("📊 Content Status")
    if st.session_state.transcript_text:
        st.success(f"✅ Transcript: {len(st.session_state.transcript_text)} chars")
    else:
        st.info("No transcript loaded")
    
    if st.session_state.pdf_text:
        st.success(f"✅ PDF: {len(st.session_state.pdf_text)} chars")
    else:
        st.info("No PDF loaded")

# Main content area with tabs
tab1, tab2, tab3, tab4 = st.tabs(["📝 Study Guide", "🎴 Flashcards", "❓ Q&A", "📚 Content"])

# Study Guide Tab
with tab1:
    st.header("Study Guide Generator")
    
    if st.button("Generate Study Guide"):
        if st.session_state.transcript_text or st.session_state.pdf_text:
            with st.spinner("Generating study guide..."):
                try:
                    builder = StudyGuideBuilder()
                    guide = builder.build_study_guide(
                        st.session_state.transcript_text,
                        st.session_state.pdf_text
                    )
                    
                    if guide:
                        st.success("Study guide generated!")
                        
                        # Display summary
                        st.subheader("📖 Summary")
                        st.write(guide.get("summary", ""))
                        
                        # Display study questions
                        st.subheader("❓ Study Questions")
                        for i, qa in enumerate(guide.get("study_questions", []), 1):
                            with st.expander(f"Question {i}: {qa['question']}"):
                                st.write(f"**Answer:** {qa['answer']}")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please load some content first (YouTube video or PDF)")

# Flashcards Tab
with tab2:
    st.header("Flashcard Generator")
    
    num_cards = st.slider("Number of flashcards to generate:", 5, 20, 10)
    
    if st.button("Generate Flashcards"):
        if st.session_state.transcript_text or st.session_state.pdf_text:
            with st.spinner("Generating flashcards..."):
                try:
                    maker = FlashcardMaker()
                    deck = maker.create_flashcard_deck(
                        st.session_state.transcript_text,
                        st.session_state.pdf_text,
                        num_cards
                    )
                    
                    if deck:
                        st.success(f"Generated {deck['total_cards']} flashcards!")
                        
                        # Display flashcards
                        for i, card in enumerate(deck["flashcards"], 1):
                            col1, col2 = st.columns(2)
                            with col1:
                                st.info(f"**Card {i} - Front:**\n{card['front']}")
                            with col2:
                                st.success(f"**Card {i} - Back:**\n{card['back']}")
                            st.divider()
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        else:
            st.warning("Please load some content first")

# Q&A Tab
with tab3:
    st.header("Interactive Q&A")
    
    # Build knowledge base if content is available
    if st.session_state.transcript_text or st.session_state.pdf_text:
        if st.button("Initialize Q&A System"):
            with st.spinner("Building knowledge base..."):
                try:
                    # Build knowledge base from current content
                    result = st.session_state.rag_system.answer_from_sources(
                        "Initialize system",
                        st.session_state.transcript_text,
                        st.session_state.pdf_text
                    )
                    st.success("Q&A system ready!")
                except Exception as e:
                    st.error(f"Error: {str(e)}")
        
        # Question input
        question = st.text_input("Ask a question about the content:")
        
        if st.button("Get Answer"):
            if question:
                with st.spinner("Finding answer..."):
                    try:
                        result = st.session_state.rag_system.answer_from_sources(
                            question,
                            st.session_state.transcript_text,
                            st.session_state.pdf_text
                        )
                        
                        # Add to history
                        st.session_state.qa_history.append(result)
                        
                        # Display answer
                        st.subheader("Answer:")
                        st.write(result["answer"])
                        
                        # Show sources
                        if result.get("sources"):
                            with st.expander("View Sources"):
                                for source in result["sources"]:
                                    st.write(f"- {source['content']}")
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
            else:
                st.warning("Please enter a question")
        
        # Display Q&A history
        if st.session_state.qa_history:
            st.divider()
            st.subheader("Q&A History")
            for i, item in enumerate(reversed(st.session_state.qa_history), 1):
                with st.expander(f"Q{i}: {item['question']}"):
                    st.write(f"**Answer:** {item['answer']}")
    else:
        st.warning("Please load some content first (YouTube video or PDF)")

# Content Tab
with tab4:
    st.header("Loaded Content Preview")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📹 Video Transcript")
        if st.session_state.transcript_text:
            st.text_area(
                "Transcript", 
                st.session_state.transcript_text[:2000] + "...", 
                height=400,
                disabled=True
            )
        else:
            st.info("No transcript loaded")
    
    with col2:
        st.subheader("📄 PDF Content")
        if st.session_state.pdf_text:
            st.text_area(
                "PDF Text", 
                st.session_state.pdf_text[:2000] + "...", 
                height=400,
                disabled=True
            )
        else:
            st.info("No PDF loaded")

# Footer
st.divider()
st.markdown("---")
st.markdown("🤖 Powered by OpenAI GPT & LangChain | 📚 GenAI Tutor Assistant v1.0")