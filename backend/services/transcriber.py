"""
Audio transcription service using OpenAI Whisper with performance optimizations
"""
import whisper
import asyncio
import logging
from typing import Dict, Optional
import os
import torch

logger = logging.getLogger(__name__)

class Transcriber:
    """Handles audio transcription using Whisper with performance optimizations"""
    
    def __init__(self):
        # Performance optimizations
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        model_size = os.getenv("WHISPER_MODEL", "base")
        
        # Use smaller model for speed if not specified
        if model_size == "base" and os.getenv("WHISPER_FAST_MODE", "false").lower() == "true":
            model_size = "tiny"  # 3x faster, slightly less accurate
            logger.info("Fast mode enabled - using tiny model for maximum speed")
        
        logger.info(f"Loading Whisper model: {model_size} on {self.device}")
        self.model = whisper.load_model(model_size, device=self.device)
        
        # Optimize model for inference
        if self.device == "cuda":
            self.model = self.model.half()  # Use FP16 for 2x speed on GPU
            logger.info("Using FP16 precision for GPU acceleration")
        
        logger.info(f"Whisper model loaded successfully on {self.device}")
    
    async def transcribe(self, audio_path: str, language: str = "en") -> Optional[Dict]:
        """
        Transcribe audio file with optimized settings
        Returns dict with 'text' and optionally 'segments'
        """
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                self._transcribe_sync,
                audio_path,
                language
            )
            return result
        except Exception as e:
            logger.error(f"Error transcribing audio: {str(e)}", exc_info=True)
            return None
    
    def _transcribe_sync(self, audio_path: str, language: str) -> Dict:
        """Synchronous transcription with performance optimizations"""
        try:
            logger.info(f"Transcribing audio: {audio_path} (device: {self.device})")
            
            # Optimized transcription parameters
            transcribe_options = {
                "language": language if language != "auto" else None,
                "task": "transcribe",
                "verbose": False,
                "fp16": self.device == "cuda",  # Use FP16 on GPU for speed
                "beam_size": 1 if os.getenv("WHISPER_FAST_MODE", "false").lower() == "true" else 5,
            }
            
            # Remove None values
            transcribe_options = {k: v for k, v in transcribe_options.items() if v is not None}
            
            result = self.model.transcribe(audio_path, **transcribe_options)
            
            logger.info(f"Transcription completed successfully")
            
            return {
                "text": result["text"],
                "language": result.get("language", language),
                "segments": result.get("segments", [])
            }
        except Exception as e:
            logger.error(f"Error in transcription: {str(e)}", exc_info=True)
            raise Exception(f"Transcription failed: {str(e)}")


