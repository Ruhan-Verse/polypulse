# PolypVision

Real-time, AI-assisted polyp segmentation using the trained U-Net checkpoint in `models/polyp_unet_final.pt`. A React and TypeScript interface captures camera or uploaded video frames and also analyzes still photos. The FastAPI service uses OpenCV to decode images, runs PyTorch inference, and returns outlined segmentation overlays with suspected regions, confidence, inference latency, and observed FPS for video.

## Project layout

```text
backend/       FastAPI WebSocket service, U-Net architecture, OpenCV processing
frontend/      Vite, React, TypeScript clinical dashboard
models/        Final trained checkpoint
notebook/      Original training notebook
```

## Run locally

Python 3.10+ and Node.js 20+ are recommended. From the project root:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt
uvicorn main:app --app-dir backend --host 127.0.0.1 --port 8000
```

For a CPU-only installation, install PyTorch first with `pip install torch --index-url https://download.pytorch.org/whl/cpu`, then install `backend/requirements.txt`. This avoids downloading CUDA libraries on machines without an NVIDIA GPU.

In another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. Grant camera access, choose a local video, or upload a photo. Camera access requires localhost or HTTPS. Images are processed locally by the running service; no frames or photos are stored. The model loads on service startup, which can take several seconds. CUDA is used automatically when available; CPU throughput depends on hardware.

For still-photo evaluation, choose **Upload photo**. Use the Overlay switch to compare the original photo with the segmented result. If you have a ground-truth mask, choose **Upload mask** after uploading the photo. The mask must have exactly the same width and height as the photo, with white polyp pixels and black background. The app reports Dice and IoU for that image. A photo alone does not provide a measurable accuracy score. Images must be at most 10 MB and no larger than 1920 × 1080 pixels.

The saved checkpoint supplies the input size, channel count, and selected probability threshold. Confidence is the mean predicted probability within each detected region, **not** a calibrated clinical likelihood. Small components below a frame-relative area threshold are excluded from the displayed findings and Dice/IoU calculation. The dashboard is intended for research and demonstration, not independent clinical diagnosis.
