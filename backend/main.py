"""
Main FastAPI application for Video Summarizer
"""
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, HttpUrl
from typing import Optional
import os
from dotenv import load_dotenv
import logging
import sys
from pathlib import Path

# Add backend directory to path
backend_dir = Path(__file__).parent
sys.path.insert(0, str(backend_dir))

from services.video_processor import VideoProcessor
from services.transcriber import Transcriber
from services.summarizer import Summarizer

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="Video Summarizer API",
    description="A production-grade API for summarizing videos from YouTube and other sources",
    version="1.0.0"
)

# CORS configuration
cors_origins = os.getenv("CORS_ORIGINS", "http://localhost:3000,http://localhost:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize services
video_processor = VideoProcessor()
transcriber = Transcriber()
summarizer = Summarizer()

# Request/Response models
class VideoSummaryRequest(BaseModel):
    url: HttpUrl
    language: Optional[str] = "en"
    summary_length: Optional[str] = "medium"  # short, medium, long

class VideoSummaryResponse(BaseModel):
    job_id: str
    status: str
    message: str

class SummaryResult(BaseModel):
    job_id: str
    status: str
    url: str
    title: Optional[str] = None
    duration: Optional[float] = None
    transcription: Optional[str] = None
    summary: Optional[str] = None
    error: Optional[str] = None

# In-memory job storage (in production, use Redis or database)
jobs = {}

@app.get("/")
async def root():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "service": "Video Summarizer API",
        "version": "1.0.0"
    }

@app.get("/health")
async def health():
    """Detailed health check"""
    return {
        "status": "healthy",
        "services": {
            "video_processor": "ready",
            "transcriber": "ready",
            "summarizer": "ready"
        }
    }

@app.post("/api/summarize", response_model=VideoSummaryResponse)
async def create_summary(request: VideoSummaryRequest, background_tasks: BackgroundTasks):
    """
    Create a video summary job
    """
    import uuid
    job_id = str(uuid.uuid4())
    
    # Initialize job
    jobs[job_id] = {
        "status": "processing",
        "url": str(request.url),
        "language": request.language,
        "summary_length": request.summary_length,
        "result": None,
        "error": None
    }
    
    # Process in background
    background_tasks.add_task(
        process_video_summary,
        job_id,
        str(request.url),
        request.language,
        request.summary_length
    )
    
    return VideoSummaryResponse(
        job_id=job_id,
        status="processing",
        message="Video summary job created. Use the job_id to check status."
    )

@app.get("/api/summary/{job_id}", response_model=SummaryResult)
async def get_summary(job_id: str):
    """
    Get the result of a summary job
    """
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    
    job = jobs[job_id]
    
    if job["status"] == "processing":
        return SummaryResult(
            job_id=job_id,
            status="processing",
            url=job["url"]
        )
    
    if job["status"] == "error":
        return SummaryResult(
            job_id=job_id,
            status="error",
            url=job["url"],
            error=job.get("error", "Unknown error")
        )
    
    result = job["result"]
    return SummaryResult(
        job_id=job_id,
        status="completed",
        url=job["url"],
        title=result.get("title"),
        duration=result.get("duration"),
        transcription=result.get("transcription"),
        summary=result.get("summary")
    )

async def process_video_summary(job_id: str, url: str, language: str, summary_length: str):
    """
    Background task to process video summary
    """
    try:
        logger.info(f"Processing video summary for job {job_id}: {url}")
        
        # Step 1: Download video and extract audio
        logger.info(f"Downloading video: {url}")
        video_info = await video_processor.download_and_extract_audio(url)
        
        if not video_info:
            raise Exception("Failed to download video")
        
        # Step 2: Transcribe audio
        logger.info(f"Transcribing audio for job {job_id}")
        transcription = await transcriber.transcribe(
            video_info["audio_path"],
            language=language
        )
        
        if not transcription:
            raise Exception("Failed to transcribe audio")
        
        # Step 3: Generate summary
        logger.info(f"Generating summary for job {job_id}")
        summary = await summarizer.summarize(
            transcription["text"],
            length=summary_length
        )
        
        # Update job with result
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["result"] = {
            "title": video_info.get("title", "Unknown"),
            "duration": video_info.get("duration", 0),
            "transcription": transcription["text"],
            "summary": summary
        }
        
        # Cleanup temporary files
        await video_processor.cleanup(video_info["audio_path"])
        if "video_path" in video_info:
            await video_processor.cleanup(video_info["video_path"])
        
        logger.info(f"Successfully completed job {job_id}")
        
    except Exception as e:
        logger.error(f"Error processing job {job_id}: {str(e)}", exc_info=True)
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = str(e)

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 8000))
    uvicorn.run(app, host=host, port=port)


