import base64
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from model import Segmenter

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv('POLYP_MODEL_PATH', ROOT / 'models' / 'polyp_unet_final.pt'))
app = FastAPI(title='Polyp Vision API')
app.add_middleware(CORSMiddleware, allow_origins=['http://localhost:5173', 'http://127.0.0.1:5173'],
                   allow_methods=['GET'], allow_headers=['*'])
segmenter = None


@app.on_event('startup')
def load_model():
    global segmenter
    segmenter = Segmenter(MODEL_PATH)


@app.get('/api/health')
def health():
    return {'ready': segmenter is not None, 'device': str(segmenter.device),
            'threshold': segmenter.threshold, 'validation_dice': segmenter.validation_dice}


@app.post('/api/image')
async def analyze_image(image: UploadFile = File(...), reference: UploadFile | None = File(None)):
    if not image.content_type or not image.content_type.startswith('image/'):
        raise HTTPException(400, 'Upload a photo image')
    if reference and (not reference.content_type or not reference.content_type.startswith('image/')):
        raise HTTPException(400, 'Upload an image reference mask')
    photo_bytes = await image.read(10_000_001)
    reference_bytes = await reference.read(10_000_001) if reference else None
    if len(photo_bytes) > 10_000_000 or (reference_bytes and len(reference_bytes) > 10_000_000):
        raise HTTPException(413, 'Image files must be at most 10 MB')
    try:
        output, metrics = segmenter.process(photo_bytes, reference=reference_bytes)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    return {**metrics, 'image': base64.b64encode(output).decode('ascii')}


@app.websocket('/ws/infer')
async def infer(websocket: WebSocket):
    await websocket.accept()
    try:
        while True:
            packet = await websocket.receive_bytes()
            try:
                image, metrics = segmenter.process(packet)
                await websocket.send_text(json.dumps({**metrics, 'image': base64.b64encode(image).decode('ascii')}))
            except (ValueError, RuntimeError) as exc:
                await websocket.send_text(json.dumps({'error': str(exc)}))
    except WebSocketDisconnect:
        pass
