# CLIP Image Classifier

A FastAPI-based image classification service using OpenAI's CLIP model. Upload an image and provide custom labels to get classification predictions with confidence scores.

## Features

- **Zero-shot image classification** using CLIP (Contrastive Language-Image Pre-training)
- **GPU acceleration** with automatic device detection (NVIDIA CUDA, Apple Metal, or CPU fallback)
- **RESTful API** with interactive Swagger documentation
- **RFC 9457 compliant** error responses
- **Performance tracking** with processing time in milliseconds

## Prerequisites

- [uv](https://docs.astral.sh/uv/) package manager
- GPU (optional, but recommended for faster inference)

## Installation

1. Clone or download this project
3. Install `uv` in necessary https://docs.astral.sh/uv/getting-started/installation/
2. Install dependencies using `uv`:

```bash
uv sync
```

This will install all required packages from `pyproject.toml`:
- FastAPI
- PyTorch
- Transformers
- Pillow
- CLIP model

## Running the Server

Start the development server:

```bash
uv run fastapi dev main.py
```

The server will start at `http://localhost:8000`

Access the interactive API documentation: `http://localhost:8000/docs`

## Usage

### Basic Classification

Make a POST request to `/classify` with:
- `file`: Image file (JPG or PNG)
- `labels`: Comma-separated classification labels

**Example with curl:**

```bash
curl -X POST "http://localhost:8000/classify" \
  -F "file=@image.jpg" \
  -F "labels=cat,dog,car,tree"
```

**Response:**

```json
{
  "filename": "image.jpg",
  "predictions": [
    {
      "label": "cat",
      "confidence": 0.95
    },
    {
      "label": "dog",
      "confidence": 0.03
    },
    {
      "label": "car",
      "confidence": 0.01
    },
    {
      "label": "tree",
      "confidence": 0.01
    }
  ],
  "process_time_ms": 425.32
}
```

## Model

Uses `openai/clip-vit-base-patch16` for inference.

- First run will download the model (~340MB)
- Subsequent runs use cached model

## Hardware Support

The service automatically detects and uses:
- **NVIDIA GPUs** - CUDA acceleration
- **Apple Silicon** - Metal Performance Shaders (MPS)
- **CPU** - Fallback for any system

## Docker

Run with Docker Compose (CPU only):

```bash
docker compose up -d --build
```

Server will be available at `http://localhost:8000`
