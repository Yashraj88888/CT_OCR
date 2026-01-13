# ============================================================================
# CashTrack OCR Backend - FastAPI Server
# Production-ready API for bill extraction
# ============================================================================

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import shutil
import os
import uuid
from datetime import datetime
import logging
from pathlib import Path

# Import the OCR pipeline
from ocr_implementation import CashTrackOCRPipeline

# ============================================================================
# Configuration
# ============================================================================

USE_GPU = os.getenv('USE_GPU', 'false').lower() == 'true'
UPLOAD_DIR = 'uploads'
MAX_FILE_SIZE = 50 * 1024 * 1024
ALLOWED_FORMATS = {'jpg', 'jpeg', 'png', 'webp'}

Path(UPLOAD_DIR).mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# FastAPI App
# ============================================================================

app = FastAPI(
    title="CashTrack OCR API",
    description="Production OCR for bill/receipt item extraction",
    version="1.0.0"
)

# CORS middleware for Flutter
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize OCR pipeline (singleton)
pipeline = None

@app.on_event("startup")
async def startup_event():
    """Initialize on startup"""
    global pipeline
    logger.info("="*60)
    logger.info("CashTrack OCR API Starting")
    logger.info("="*60)
    logger.info(f"GPU Enabled: {USE_GPU}")
    logger.info(f"Upload Directory: {UPLOAD_DIR}")
    logger.info("="*60)
    
    pipeline = CashTrackOCRPipeline(use_gpu=USE_GPU)

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "gpu_enabled": USE_GPU
    }

@app.get("/info")
async def get_info():
    """Get API information"""
    return {
        "name": "CashTrack OCR API",
        "version": "1.0.0",
        "max_file_size_mb": MAX_FILE_SIZE / (1024 * 1024),
        "allowed_formats": list(ALLOWED_FORMATS),
        "capabilities": [
            "Bill/Receipt OCR",
            "Item extraction",
            "Price parsing",
            "Multi-layer validation",
            "Expense splitting suggestions"
        ]
    }

@app.post("/extract_bill")
async def extract_bill(file: UploadFile = File(...), debug: bool = False):
    """Extract items from a bill/receipt image"""
    request_id = str(uuid.uuid4())[:8]
    start_time = datetime.now()
    
    logger.info(f"[{request_id}] Received extraction request for {file.filename}")
    
    # Validate file
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        ext = file.filename.rsplit('.', 1)[-1].lower()
        if ext not in ALLOWED_FORMATS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid format: .{ext}. Allowed: {ALLOWED_FORMATS}"
            )
        
        if file.size and file.size > MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large: {file.size / (1024*1024):.1f}MB"
            )
    except HTTPException:
        raise
    except Exception as e:
        logger.warning(f"[{request_id}] Validation failed: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    
    # Save uploaded file
    upload_path = os.path.join(UPLOAD_DIR, f"{request_id}_{file.filename}")
    try:
        with open(upload_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f"[{request_id}] Saved file to {upload_path}")
    except Exception as e:
        logger.error(f"[{request_id}] Failed to save file: {e}")
        raise HTTPException(status_code=500, detail="Failed to save file")
    
    # Process bill
    try:
        result = pipeline.process_bill(upload_path, save_preprocessed=debug)
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        response = {
            'items': [
                {
                    'name': item.name,
                    'quantity': item.quantity,
                    'unit_price': item.unit_price,
                    'total_price': item.total_price,
                    'confidence': item.confidence
                }
                for item in result.items
            ],
            'merchant_name': result.merchant_name,
            'transaction_date': result.transaction_date,
            'total_amount': result.total_amount,
            'raw_text': result.raw_text,
            'confidence_level': result.confidence_level,
            'requires_review': result.requires_review,
            'issues': result.issues,
            'corrections': result.corrections,
            'ocr_confidence': result.ocr_confidence,
            'processing_time_seconds': elapsed,
            'request_id': request_id
        }
        
        logger.info(
            f"[{request_id}] Extraction complete: "
            f"{len(result.items)} items, confidence={result.confidence_level}, "
            f"time={elapsed:.1f}s"
        )
        
        return JSONResponse(response)
    
    except Exception as e:
        logger.error(f"[{request_id}] Processing failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Processing failed: {str(e)}"
        )
    
    finally:
        # Cleanup
        try:
            if os.path.exists(upload_path):
                os.remove(upload_path)
                logger.debug(f"Cleaned up {upload_path}")
        except Exception as e:
            logger.warning(f"Failed to cleanup {upload_path}: {e}")

@app.post("/batch_extract")
async def batch_extract(files: list[UploadFile] = File(...)):
    """Process multiple bills in batch"""
    request_id = str(uuid.uuid4())[:8]
    logger.info(f"[{request_id}] Batch extraction for {len(files)} files")
    
    results = []
    
    for i, file in enumerate(files):
        try:
            logger.info(f"[{request_id}] Processing file {i+1}/{len(files)}: {file.filename}")
            response = await extract_bill(file)
            results.append(response.body.decode() if hasattr(response, 'body') else response)
        
        except Exception as e:
            logger.warning(f"[{request_id}] Failed to process {file.filename}: {e}")
            results.append({
                "error": str(e),
                "filename": file.filename
            })
    
    return {
        "request_id": request_id,
        "total_files": len(files),
        "successful": len([r for r in results if 'error' not in r]),
        "failed": len([r for r in results if 'error' in r]),
        "results": results
    }

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("CashTrack OCR API Shutting Down")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        workers=1,
        log_level="info"
    )
