"""
Video processing service for downloading and extracting audio from videos
"""
import os
import yt_dlp
import asyncio
from pathlib import Path
import logging
from typing import Dict, Optional

logger = logging.getLogger(__name__)

class VideoProcessor:
    """Handles video downloading and audio extraction"""
    
    def __init__(self):
        self.temp_dir = Path(os.getenv("TEMP_DIR", "./temp"))
        self.temp_dir.mkdir(exist_ok=True)
        # Allow up to 2 hours (7200 seconds) by default
        self.max_duration = int(os.getenv("MAX_VIDEO_DURATION", 7200))
    
    async def download_and_extract_audio(self, url: str) -> Optional[Dict]:
        """
        Download video and extract audio
        Returns dict with video_info, audio_path, and optionally video_path
        """
        try:
            # Run yt-dlp in executor to avoid blocking
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                self._download_video,
                url
            )
            return result
        except Exception as e:
            logger.error(f"Error downloading video: {str(e)}", exc_info=True)
            return None
    
    def _download_video(self, url: str) -> Dict:
        """Synchronous video download using yt-dlp"""
        import uuid
        
        # Create unique filename
        job_id = str(uuid.uuid4())
        audio_path = self.temp_dir / f"{job_id}.mp3"
        
        # Configure yt-dlp options with restrictions workarounds
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': str(audio_path).replace('.mp3', '.%(ext)s'),
            'postprocessors': [{
                'key': 'FFmpegExtractAudio',
                'preferredcodec': 'mp3',
                'preferredquality': '192',
            }],
            'quiet': False,
            'no_warnings': False,
            'extract_flat': False,
            'noplaylist': True,
            # Workarounds for YouTube restrictions
            'user_agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'referer': 'https://www.youtube.com/',
            'extractor_args': {
                'youtube': {
                    'player_client': ['android', 'web'],
                    'player_skip': ['webpage', 'configs'],
                }
            },
            'retries': 3,
            'fragment_retries': 3,
            'ignoreerrors': False,
            'http_headers': {
                'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
                'Accept-Language': 'en-us,en;q=0.5',
                'Accept-Encoding': 'gzip, deflate',
                'Accept-Charset': 'ISO-8859-1,utf-8;q=0.7,*;q=0.7',
                'Keep-Alive': '300',
                'Connection': 'keep-alive',
            },
        }
        
        video_info = {}
        
        try:
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                # Extract info first
                info = ydl.extract_info(url, download=False)
                
                # Check duration
                duration = info.get('duration', 0)
                if duration > self.max_duration:
                    raise ValueError(
                        f"Video duration ({duration}s) exceeds maximum allowed duration ({self.max_duration}s)"
                    )
                
                video_info = {
                    'title': info.get('title', 'Unknown'),
                    'duration': duration,
                    'uploader': info.get('uploader', 'Unknown'),
                    'description': info.get('description', ''),
                }
                
                # Download and extract audio
                ydl.download([url])
                
                # Find the actual output file
                possible_paths = [
                    audio_path,
                    self.temp_dir / f"{job_id}.m4a",
                    self.temp_dir / f"{job_id}.webm",
                ]
                
                actual_audio_path = None
                for path in possible_paths:
                    if path.exists():
                        actual_audio_path = path
                        break
                
                if not actual_audio_path:
                    for file in self.temp_dir.glob(f"{job_id}.*"):
                        if file.suffix in ['.mp3', '.m4a', '.webm', '.ogg']:
                            actual_audio_path = file
                            break
                
                if not actual_audio_path or not actual_audio_path.exists():
                    raise Exception("Failed to extract audio file")
                
                # Rename to .mp3 if needed
                if actual_audio_path.suffix != '.mp3':
                    final_audio_path = actual_audio_path.with_suffix('.mp3')
                    import shutil
                    shutil.move(str(actual_audio_path), str(final_audio_path))
                    actual_audio_path = final_audio_path
                
                video_info['audio_path'] = str(actual_audio_path)
                return video_info
                
        except yt_dlp.utils.DownloadError as e:
            error_msg = str(e)
            logger.error(f"yt-dlp download error: {error_msg}")
            
            if "403" in error_msg or "Forbidden" in error_msg:
                raise Exception(
                    "Video download blocked (403 Forbidden). This may be due to:\n"
                    "- Age or region restrictions\n"
                    "- YouTube Restricted Mode enabled\n"
                    "- Video privacy settings\n"
                    "- Network/content filters\n\n"
                    "Try: Using a different video, checking video accessibility in a browser, "
                    "or disabling Restricted Mode if enabled."
                )
            elif "Private video" in error_msg or "private" in error_msg.lower():
                raise Exception("This video is private and cannot be downloaded.")
            elif "Video unavailable" in error_msg or "unavailable" in error_msg.lower():
                raise Exception("Video is unavailable. It may have been removed or is not accessible.")
            elif "Sign in" in error_msg or "authentication" in error_msg.lower():
                raise Exception("Video requires sign-in or age verification. Cannot download restricted content.")
            else:
                raise Exception(f"Failed to download video: {error_msg}")
        except Exception as e:
            logger.error(f"Error in video download: {str(e)}", exc_info=True)
            raise
    
    async def cleanup(self, file_path: str):
        """Remove temporary file"""
        try:
            path = Path(file_path)
            if path.exists():
                path.unlink()
                logger.info(f"Cleaned up file: {file_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup file {file_path}: {str(e)}")

