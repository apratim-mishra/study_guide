
import os
import logging
from pathlib import Path
import json
import whisper



logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class AudioTranscriber:
    def __init__(self, model_name: str = "base", output_dir: str = "data/transcripts"):
        self.model_name = model_name
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized AudioTranscriber with model: {model_name}")
        self.model = whisper.load_model(model_name)
        logger.info(f"Model loaded: {self.model}")


    def transcribe(self, audio_path: str) -> dict:
        """Transcribe audio file to text"""
        try:
            logger.info(f"Transcribing: {audio_path}")
            
            # Transcribe with Whisper
            result = self.model.transcribe(audio_path)
            
            # Extract key information
            transcription = {
                "text": result["text"].strip(),
                "language": result["language"],
                "segments": [
                    {
                        "start": seg["start"],
                        "end": seg["end"], 
                        "text": seg["text"].strip()
                    }
                    for seg in result["segments"]
                ]
            }
            
            logger.info(f"Transcription complete: {len(transcription['text'])} characters")
            return transcription
            
        except Exception as e:
            logger.error(f"Transcription failed: {str(e)}")
            return None
        
    def save_transcription(self, transcription: dict, filename: str) -> str:

        base_path = self.output_dir / filename
        json_path = f"{base_path}.json"

        with open(json_path, "w") as f:
            json.dump(transcription, f, indent=4)
        # Save as plain text
        txt_path = f"{base_path}.txt"
        with open(txt_path, 'w') as f:
            f.write(transcription["text"])
        
        logger.info(f"Saved transcription: {txt_path}")
        return txt_path
    
if __name__ == "__main__":
    transcriber = AudioTranscriber()
    test_audio = "data/audio/test_video.wav"

    if Path(test_audio).exists():
        result = transcriber.transcribe(test_audio)
        if result:
            print(f"Transcription complete: {result['text'][:200]}...")
            output_path = transcriber.save_transcription(result, "test_transcript")
            print(f"Saved to: {output_path}")
        else:
            print("Transcription failed")
    else:
        print(f"Audio file not found: {test_audio}")