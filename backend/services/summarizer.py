"""
Text summarization service using open-source models (Hugging Face)
"""
import os
import logging
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

class Summarizer:
    """Handles text summarization using open-source models"""
    
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_name = os.getenv("SUMMARIZATION_MODEL", "sshleifer/distilbart-cnn-12-6")
        self.summarizer_pipeline = None
        self._model_loaded = False
    
    def _load_model(self):
        """Lazy load the model when first needed"""
        if self._model_loaded:
            return
            
        try:
            logger.info(f"Loading summarization model: {self.model_name}")
            from transformers import pipeline
            import torch
            
            # Detect GPU for faster processing
            device = 0 if torch.cuda.is_available() else -1
            device_name = "GPU" if device == 0 else "CPU"
            logger.info(f"Using {device_name} for summarization")
            
            # Load summarization pipeline with optimizations
            self.summarizer_pipeline = pipeline(
                "summarization",
                model=self.model_name,
                device=device,
                framework="pt",
                torch_dtype=torch.float16 if device == 0 else torch.float32,
            )
            self._model_loaded = True
            logger.info(f"Summarization model loaded successfully: {self.model_name}")
        except Exception as e:
            logger.warning(f"Could not load transformer model: {str(e)}")
            logger.info("Will use extractive summarization fallback")
            self.summarizer_pipeline = None
            self._model_loaded = True
    
    async def summarize(self, text: str, length: str = "medium") -> str:
        """
        Summarize text using open-source models
        length: 'short', 'medium', or 'long'
        """
        try:
            # Clean and prepare text
            text = self._preprocess_text(text)
            
            if not text or len(text.strip()) < 50:
                return "Transcript is too short to generate a meaningful summary."
            
            # Load model if not already loaded
            if not self._model_loaded:
                self._load_model()
            
            # Try transformer model first
            if self.summarizer_pipeline:
                return await self._summarize_with_transformer(text, length)
            else:
                # Fallback to extractive summarization
                return await self._summarize_extractive(text, length)
        except Exception as e:
            logger.error(f"Error summarizing text: {str(e)}", exc_info=True)
            return await self._summarize_extractive(text, length)
    
    def _preprocess_text(self, text: str) -> str:
        """Clean and preprocess text for summarization"""
        text = " ".join(text.split())
        max_length = 1024 * 4
        if len(text) > max_length:
            half = max_length // 2
            text = text[:half] + " ... " + text[-half:]
        return text
    
    async def _summarize_with_transformer(self, text: str, length: str) -> str:
        """Summarize using Hugging Face transformer model"""
        import asyncio
        
        text_length = len(text.split())
        
        if length == "short":
            max_length = min(80, text_length // 8)
            min_length = 30
        elif length == "long":
            max_length = min(250, text_length // 3)
            min_length = 100
        else:  # medium
            max_length = min(150, text_length // 5)
            min_length = 50
        
        max_length = max(30, min(max_length, 250))
        min_length = max(20, min(min_length, max_length - 10))
        
        try:
            loop = asyncio.get_event_loop()
            result = await loop.run_in_executor(
                None,
                lambda: self.summarizer_pipeline(
                    text,
                    max_length=max_length,
                    min_length=min_length,
                    do_sample=False,
                    truncation=True
                )
            )
            
            summary = result[0]["summary_text"]
            logger.info(f"Generated summary using transformer (length: {len(summary)} chars)")
            return summary.strip()
            
        except Exception as e:
            logger.error(f"Transformer summarization error: {str(e)}")
            raise
    
    async def _summarize_extractive(self, text: str, length: str) -> str:
        """Advanced extractive summarization using TF-IDF and sentence ranking"""
        import re
        import math
        from collections import Counter
        
        sentences = re.split(r'[.!?]+', text)
        sentences = [s.strip() for s in sentences if len(s.strip()) > 20]
        
        if len(sentences) < 3:
            return ". ".join(sentences[:3]) + "."
        
        words = re.findall(r'\b\w+\b', text.lower())
        word_freq = Counter(words)
        total_words = len(words)
        
        sentence_scores = []
        for sentence in sentences:
            sentence_words = re.findall(r'\b\w+\b', sentence.lower())
            if not sentence_words:
                continue
            
            score = 0
            for word in set(sentence_words):
                word_count = word_freq.get(word, 0)
                tf = sentence_words.count(word) / len(sentence_words)
                idf = math.log(total_words / (word_count + 1))
                score += tf * idf
            
            position_bonus = 0
            sentence_index = sentences.index(sentence)
            if sentence_index < len(sentences) * 0.1:
                position_bonus = 0.5
            elif sentence_index > len(sentences) * 0.9:
                position_bonus = 0.3
            
            sentence_scores.append((sentence, score + position_bonus))
        
        sentence_scores.sort(key=lambda x: x[1], reverse=True)
        
        if length == "short":
            num_sentences = min(3, len(sentences))
        elif length == "long":
            num_sentences = min(max(8, len(sentences) // 3), len(sentences))
        else:
            num_sentences = min(5, len(sentences))
        
        selected_sentences = sentence_scores[:num_sentences]
        selected_sentences.sort(key=lambda x: sentences.index(x[0]))
        
        summary = ". ".join([s[0] for s in selected_sentences])
        if summary and not summary.endswith('.'):
            summary += "."
        
        logger.info(f"Generated extractive summary (length: {len(summary)} chars)")
        return summary if summary else "Unable to generate summary from transcript."


