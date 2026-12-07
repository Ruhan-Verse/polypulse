import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn


class DoubleConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class UNet(nn.Module):
    def __init__(self, base=32):
        super().__init__()
        self.enc1 = DoubleConv(3, base); self.enc2 = DoubleConv(base, base * 2)
        self.enc3 = DoubleConv(base * 2, base * 4); self.enc4 = DoubleConv(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2); self.bridge = DoubleConv(base * 8, base * 16)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2); self.dec4 = DoubleConv(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2); self.dec3 = DoubleConv(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2); self.dec2 = DoubleConv(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2); self.dec1 = DoubleConv(base * 2, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x):
        e1 = self.enc1(x); e2 = self.enc2(self.pool(e1)); e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3)); b = self.bridge(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


class Segmenter:
    def __init__(self, checkpoint_path: Path):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        self.size = int(checkpoint['image_size'])
        self.threshold = float(checkpoint.get('threshold', 0.5))
        self.validation_dice = float(checkpoint.get('val_dice', 0))
        self.model = UNet(int(checkpoint['base_channels'])).to(self.device)
        self.model.load_state_dict(checkpoint['state_dict'])
        self.model.eval()

    @torch.inference_mode()
    def process(self, encoded: bytes, opacity: float = 0.38, reference: bytes | None = None):
        frame = cv2.imdecode(np.frombuffer(encoded, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('Invalid image frame')
        height, width = frame.shape[:2]
        if width > 1920 or height > 1080:
            raise ValueError('Frame exceeds 1920×1080 limit')
        started = time.perf_counter()
        rgb = cv2.cvtColor(cv2.resize(frame, (self.size, self.size)), cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float().unsqueeze(0).to(self.device) / 255.0
        probabilities = torch.sigmoid(self.model(tensor))[0, 0].cpu().numpy()
        probabilities = cv2.resize(probabilities, (width, height), interpolation=cv2.INTER_LINEAR)
        mask = (probabilities >= self.threshold).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        regions = []
        filtered = np.zeros_like(mask)
        min_area = max(24, int(width * height * 0.00015))
        for index in range(1, count):
            x, y, w, h, area = [int(v) for v in stats[index]]
            if area < min_area:
                continue
            component = labels == index
            filtered[component] = 1
            regions.append({'x': x, 'y': y, 'width': w, 'height': h,
                            'confidence': round(float(probabilities[component].mean()), 3), 'area_px': area})
        regions.sort(key=lambda item: item['area_px'], reverse=True)
        overlay = frame.copy()
        overlay[filtered > 0] = (36, 194, 69)
        output = cv2.addWeighted(overlay, opacity, frame, 1 - opacity, 0)
        contours, _ = cv2.findContours(filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(output, contours, -1, (95, 247, 115), 2)
        for region in regions:
            cv2.rectangle(output, (region['x'], region['y']),
                          (region['x'] + region['width'], region['y'] + region['height']), (48, 228, 112), 1)
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        ok, jpeg = cv2.imencode('.jpg', output, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not ok:
            raise RuntimeError('Could not encode output frame')
        metrics = {'regions': regions, 'latency_ms': latency_ms,
                                'confidence': max((r['confidence'] for r in regions), default=0),
                                'threshold': self.threshold, 'width': width, 'height': height}
        if reference is not None:
            truth = cv2.imdecode(np.frombuffer(reference, np.uint8), cv2.IMREAD_GRAYSCALE)
            if truth is None:
                raise ValueError('Invalid reference mask')
            if truth.shape != mask.shape:
                raise ValueError('Reference mask dimensions must match the photo')
            ground_truth = truth > 127
            prediction = filtered > 0
            intersection = int(np.count_nonzero(prediction & ground_truth))
            predicted_area = int(np.count_nonzero(prediction))
            truth_area = int(np.count_nonzero(ground_truth))
            union = predicted_area + truth_area - intersection
            metrics['dice'] = round(2 * intersection / (predicted_area + truth_area), 4) if predicted_area + truth_area else 1.0
            metrics['iou'] = round(intersection / union, 4) if union else 1.0
        return jpeg.tobytes(), metrics
