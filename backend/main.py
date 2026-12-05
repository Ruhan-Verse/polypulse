import base64
import json
import os
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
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
