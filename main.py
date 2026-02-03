import io
import time
from typing import List, Optional
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from PIL import Image
import torch
from transformers import CLIPProcessor, CLIPModel

class Prediction(BaseModel):
    label: str 
    confidence: float

class ClassificationResponse(BaseModel):
    filename: str
    predictions: List[Prediction]
    process_time_ms: float

class ProblemDetails(BaseModel):
    """RFC 9457 Problem Details for HTTP APIs"""
    type: str = Field(..., description="A URI reference that identifies the problem type")
    title: str = Field(..., description="A short, human-readable summary of the problem type")
    status: int = Field(..., description="The HTTP status code")
    detail: str = Field(..., description="A human-readable explanation specific to this occurrence")
    instance: Optional[str] = Field(None, description="A URI reference that identifies the specific occurrence")

app = FastAPI(title="CLIP Image Classifier", version="1.0")

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

MODEL_ID = "openai/clip-vit-base-patch16"

print(f"Loading model {MODEL_ID} to {device}...")
model = CLIPModel.from_pretrained(MODEL_ID).to(device) # pyright: ignore[reportArgumentType]
processor = CLIPProcessor.from_pretrained(MODEL_ID)

@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Convert HTTPException to RFC 9457 Problem Details format"""
    problem = ProblemDetails(
        type=f"https://httpstatuses.com/{exc.status_code}",
        title=get_status_title(exc.status_code),
        status=exc.status_code,
        detail=exc.detail,
        instance=str(request.url)
    )
    return JSONResponse(
        status_code=exc.status_code,
        content=problem.model_dump(exclude_none=True),
        headers=exc.headers
    )

def get_status_title(status_code: int) -> str:
    """Get standard HTTP status title"""
    titles = {
        400: "Bad Request",
        404: "Not Found",
        500: "Internal Server Error"
    }
    return titles.get(status_code, "Error")

@app.get("/", include_in_schema=False)
async def redirect_to_docs():
    return RedirectResponse(url="/docs")


@app.post(
    "/classify", 
    response_model=ClassificationResponse,
    responses={
        400: {"model": ProblemDetails, "description": "Bad Request - Invalid input"},
        500: {"model": ProblemDetails, "description": "Internal Server Error"}
    },
    summary="Classify an image using CLIP",
    description="Upload an image and provide labels as a list of strings."
)
async def classify_image(
    file: UploadFile = File(..., description="The image file to classify (JPG/PNG)"), 
    labels: str = Form(..., description="Comma-separated labels, e.g., cat,dog,car")
):
    start_time = time.time()
    print(labels)
    print(type(labels))

    # 1. Validate Input
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail=f"File {file.filename} is not an image.")

    try:
        # 2. Process Image
        content = await file.read()
        image = Image.open(io.BytesIO(content)).convert("RGB")

        # 3. Process Labels
        candidate_labels = [l.strip() for l in labels.split(",") if l.strip()]
        if not candidate_labels:
            raise HTTPException(status_code=400, detail="No valid labels provided.")

        # 4. Inference
        inputs = processor(text=candidate_labels, images=image, return_tensors="pt", padding=True).to(device) # pyright: ignore[reportCallIssue]
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        # Calculate probabilities
        probs = outputs.logits_per_image.softmax(dim=1).cpu().numpy()[0]

        # 5. Build Typed Response
        predictions = [
            Prediction(label=candidate_labels[i], confidence=float(probs[i]))
            for i in range(len(candidate_labels))
        ]
        
        # Sort by highest confidence
        predictions.sort(key=lambda x: x.confidence, reverse=True)

        end_time = time.time()
        
        return ClassificationResponse(
            filename=str(file.filename),
            predictions=predictions,
            process_time_ms=round((end_time - start_time) * 1000, 2)
        )

    except Exception as e:
        # Log error here in a real app
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

# To run: uv run fastapi dev main.py