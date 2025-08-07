import os
import yt_dlp
from pathlib import Path
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class YoutubeDownloader:
    def __init__(self, output_dir: str = "data/audio"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def download(self, url: str, filename: str = None):

        ydl_opts = {
                'format': 'bestaudio/best',
                'extractaudio': True,
                'audioformat': 'wav',
                'outtmpl': str(self.output_dir / '%(title)s.%(ext)s'),
                'postprocessors': [{
                    'key': 'FFmpegExtractAudio',
                    'preferredcodec': 'wav',
                }],
                'quiet': True,
            }
        if filename:
            # override template if user supplied a name
            ydl_opts["outtmpl"] = str(self.output_dir / f"{filename}.%(ext)s")

        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)

            # yt-dlp reports the converted file in requested_downloads
            downloads = info.get("requested_downloads") or []
            if downloads:
                audio_path = Path(downloads[0]["filepath"])
            else:
                # fallback to title or custom filename
                base = filename or info.get("title", "unknown")
                audio_path = self.output_dir / f"{base}.wav"

            if audio_path.exists():
                logger.info(f"Downloaded: {audio_path}")
                return str(audio_path)
            else:
                raise FileNotFoundError(f"Audio file not found: {audio_path}")

        except Exception as e:
            logger.error(f"Download failed: {e}")
            return None

           


if __name__ == "__main__":
    downloader = YoutubeDownloader()
    
    # Read URL from file
    try:
        with open("data/example_video_url.txt", "r") as f:
            test_url = f.read().strip()
        
        if not test_url:
            raise ValueError("URL file is empty")
            
        print(f"Using URL from file: {test_url}")
        result = downloader.download(test_url, "test_video")
        
        if result:
            print(f"Success: {result}")
        else:
            print("Download failed")
            
    except FileNotFoundError:
        print("Error: data/example_video_url.txt not found")
    except Exception as e:
        print(f"Error reading URL file: {e}")