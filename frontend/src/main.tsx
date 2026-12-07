import React, { useCallback, useEffect, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { Activity, Camera, CircleHelp, Clock3, Crosshair, Gauge, ImagePlus, Maximize2, Pause, Play, ShieldCheck, Square, Video, Wifi, WifiOff } from 'lucide-react';
import './style.css';

type Region = { x: number; y: number; width: number; height: number; confidence: number; area_px: number };
type Result = { image: string; regions: Region[]; confidence: number; latency_ms: number; threshold: number; width: number; height: number; dice?: number; iou?: number; error?: string };
type Health = { ready: boolean; device: string; threshold: number; validation_dice: number };

function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [status, setStatus] = useState<'idle' | 'connecting' | 'live' | 'paused'>('idle');
  const [result, setResult] = useState<Result | null>(null);
  const [fps, setFps] = useState(0);
  const [error, setError] = useState('');
  const [seconds, setSeconds] = useState(0);
  const [showOverlay, setShowOverlay] = useState(true);
  const [photoUrl, setPhotoUrl] = useState<string | null>(null);
  const [photoName, setPhotoName] = useState('');
  const [referenceName, setReferenceName] = useState('');
  const [photoLoading, setPhotoLoading] = useState(false);
  const photoFile = useRef<File | null>(null);
  const photoRequest = useRef<AbortController | null>(null);
  const [source, setSource] = useState<'camera' | 'file'>('camera');
  const video = useRef<HTMLVideoElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const display = useRef<HTMLDivElement>(null);
  const socket = useRef<WebSocket | null>(null);
  const stream = useRef<MediaStream | null>(null);
  const timer = useRef<number | null>(null);
  const pending = useRef(false);
  const lastFrame = useRef(0);
  const fileUrl = useRef<string | null>(null);

  useEffect(() => { fetch('/api/health').then(r => r.json()).then(setHealth).catch(() => setError('Inference service unavailable. Start the backend to begin.')); }, []);
  useEffect(() => { if (status !== 'live') return; const id = window.setInterval(() => setSeconds(s => s + 1), 1000); return () => clearInterval(id); }, [status]);

  const stop = useCallback(() => {
    if (timer.current) window.clearInterval(timer.current);
    timer.current = null;
    socket.current?.close(); socket.current = null;
    stream.current?.getTracks().forEach(track => track.stop()); stream.current = null;
    if (video.current) { video.current.pause(); video.current.srcObject = null; video.current.removeAttribute('src'); }
    if (fileUrl.current) URL.revokeObjectURL(fileUrl.current);
    fileUrl.current = null; pending.current = false;
    photoRequest.current?.abort(); photoRequest.current = null;
    if (photoUrl) URL.revokeObjectURL(photoUrl);
    photoFile.current = null; setPhotoUrl(null); setPhotoName(''); setReferenceName(''); setPhotoLoading(false);
    setStatus('idle'); setResult(null); setFps(0); setSeconds(0);
  }, [photoUrl]);
  useEffect(() => () => { photoRequest.current?.abort(); }, []);

  const sendFrame = useCallback(() => {
    const vid = video.current, cvs = canvas.current, ws = socket.current;
    if (!vid || !cvs || !ws || ws.readyState !== WebSocket.OPEN || pending.current || vid.readyState < 2 || vid.paused) return;
    const scale = Math.min(1, 960 / vid.videoWidth);
    cvs.width = Math.round(vid.videoWidth * scale); cvs.height = Math.round(vid.videoHeight * scale);
    cvs.getContext('2d')?.drawImage(vid, 0, 0, cvs.width, cvs.height);
    pending.current = true;
    cvs.toBlob(blob => { if (blob && ws.readyState === WebSocket.OPEN) ws.send(blob); else pending.current = false; }, 'image/jpeg', .78);
  }, []);

  const start = async (mode: 'camera' | 'file', file?: File) => {
    stop(); setError(''); setSource(mode); setStatus('connecting');
    try {
      const vid = video.current!;
      if (mode === 'camera') {
        stream.current = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
        vid.srcObject = stream.current;
      } else if (file) { fileUrl.current = URL.createObjectURL(file); vid.src = fileUrl.current; vid.loop = true; }
      else throw new Error('Choose a video file to analyze.');
      await vid.play();
      const ws = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/ws/infer`);
      socket.current = ws;
      ws.onopen = () => { setStatus('live'); timer.current = window.setInterval(sendFrame, 100); };
      ws.onmessage = event => {
        pending.current = false;
        const data: Result = JSON.parse(event.data);
        if (data.error) { setError(data.error); return; }
        setResult(data);
        const now = performance.now(); if (lastFrame.current) setFps(Math.round(1000 / (now - lastFrame.current))); lastFrame.current = now;
      };
      ws.onerror = () => setError('Connection to the inference service failed.');
      ws.onclose = () => { pending.current = false; setStatus(s => s === 'idle' ? s : 'paused'); };
    } catch (cause) { stop(); setError(cause instanceof Error ? cause.message : 'Unable to open video source.'); }
  };

  const analyzePhoto = async (file: File, reference?: File) => {
    if (file.size > 10_000_000 || (reference && reference.size > 10_000_000)) { setError('Each image must be at most 10 MB.'); return; }
    photoRequest.current?.abort();
    const controller = new AbortController(); photoRequest.current = controller;
    setPhotoLoading(true); setError(''); setResult(null);
    const form = new FormData(); form.append('image', file);
    if (reference) form.append('reference', reference);
    try {
      const response = await fetch('/api/image', { method: 'POST', body: form, signal: controller.signal });
      const data = await response.json();
      if (!response.ok) throw new Error(data.detail || 'Photo analysis failed.');
      setResult(data as Result);
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Photo analysis failed.');
    } finally { if (photoRequest.current === controller) { photoRequest.current = null; setPhotoLoading(false); } }
  };

  const uploadPhoto = (file: File) => {
    if (!file.type.startsWith('image/')) { setError('Choose an image file.'); return; }
    stop(); photoFile.current = file;
    setPhotoUrl(URL.createObjectURL(file)); setPhotoName(file.name);
    void analyzePhoto(file);
  };

  const togglePause = () => {
    if (status === 'live') { video.current?.pause(); setStatus('paused'); }
    else if (status === 'paused' && socket.current?.readyState === WebSocket.OPEN) { video.current?.play(); setStatus('live'); }
    else if (status === 'paused') { setError('Connection closed. Start a new session.'); stop(); }
  };
  const clock = `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
  const active = status === 'live' || status === 'paused';
  const hasPhoto = Boolean(photoUrl);

  return <div className="app">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Activity size={23}/></div><div><strong>polyp<span>vision</span></strong><small>CLINICAL IMAGING AI</small></div></div>
      <div className="nav-label">WORKSPACE</div>
      <div className="nav-item selected"><Video size={18}/> Live analysis <span className="nav-indicator"/></div>
      <div className="sidebar-bottom"><div className="model-card"><div className="model-icon"><ShieldCheck size={18}/></div><div><b>U-Net model</b><small>{health?.ready ? 'Ready for inference' : 'Awaiting service'}</small></div><span className={`tiny-dot ${health?.ready ? '' : 'muted'}`}/></div><div className="sidebar-note">AI assisted visualization for research use. Clinical decisions require independent assessment.</div></div>
    </aside>
    <main className="main">
      <header className="topbar"><div className="breadcrumb">Workspace <span>/</span> <b>Live analysis</b></div><div className="top-right"><span className={`connection ${health?.ready ? '' : 'offline'}`}>{health?.ready ? <Wifi size={15}/> : <WifiOff size={15}/>} {health?.ready ? 'System ready' : 'Service offline'}</span><div className="avatar">RV</div></div></header>
      <div className="content"><div className="heading"><div><div className="eyebrow">AI-ASSISTED SEGMENTATION <span/></div><h1>Polyp analysis</h1><p>Analyze a photo or visualize suspected regions in a live endoscopy feed.</p></div><div className="session-badge"><span className={active ? 'pulse-dot' : 'static-dot'}/> {active ? status.toUpperCase() : hasPhoto ? 'PHOTO ANALYSIS' : 'NO ACTIVE SESSION'}</div></div>
      <div className="workspace-grid"><section className="viewer-card"><div className="card-top"><div className="card-title"><Crosshair size={18}/> Image viewer <span className="divider"/> <span className="subtle">{hasPhoto ? photoName : source === 'file' && active ? 'Uploaded video' : 'Camera source'}</span></div><div className="live-pill"><span/> {status === 'live' ? 'LIVE' : hasPhoto ? 'PHOTO' : 'STANDBY'}</div></div>
        <div className="viewer" ref={display}><video ref={video} playsInline muted className={active && !showOverlay ? "raw-video" : "hidden-video"}/><canvas ref={canvas} className="hidden-video"/>{(active || hasPhoto) && result && showOverlay ? <img className="output-image" src={`data:image/jpeg;base64,${result.image}`} alt="Polyp segmentation overlay"/> : null}{hasPhoto && photoUrl && (!result || !showOverlay) ? <img className="output-image" src={photoUrl} alt="Uploaded endoscopy photo"/> : null}{hasPhoto && photoLoading ? <div className="photo-loading">Analyzing photo…</div> : null}
          {!active && !hasPhoto && <div className="empty-state"><div className="empty-icon"><Camera size={31} strokeWidth={1.5}/></div><h2>Your feed is ready when you are</h2><p>Upload a photo, connect a camera, or load a video<br/>to begin AI-assisted segmentation.</p><button className="primary" onClick={() => start('camera')} disabled={!health?.ready}><Camera size={17}/> Start camera</button><label className="upload-link">Or upload a video<input type="file" accept="video/*" hidden onChange={e => { const f = e.target.files?.[0]; if (f) start('file', f); e.target.value = ''; }}/></label><label className="upload-link">Or upload a photo<input type="file" accept="image/*" hidden onChange={e => { const f = e.target.files?.[0]; if (f) uploadPhoto(f); e.target.value = ''; }}/></label></div>}
          {active && <div className="view-overlay"><span><span className="red-dot"/> {clock}</span><span>AI SEGMENTATION <span className="overlay-dot"/> ON</span></div>}
        </div><div className="viewer-footer"><div className="controls">{!active && !hasPhoto ? <button className="control-primary" onClick={() => start('camera')} disabled={!health?.ready}><Camera size={17}/> Start camera</button> : active ? <><button className="control-primary" onClick={togglePause}>{status === 'live' ? <Pause size={16}/> : <Play size={16}/>} {status === 'live' ? 'Pause' : 'Resume'}</button><button className="control-stop" onClick={stop}><Square size={15}/> End session</button></> : <button className="control-stop" onClick={stop}><Square size={15}/> Clear photo</button>}<label className="control-secondary"><Video size={17}/> {active ? 'Change video' : 'Upload video'}<input type="file" accept="video/*" hidden onChange={e => { const f = e.target.files?.[0]; if (f) start('file', f); e.target.value = ''; }}/></label><label className="control-secondary"><ImagePlus size={17}/> {hasPhoto ? 'Change photo' : 'Upload photo'}<input type="file" accept="image/*" hidden onChange={e => { const f = e.target.files?.[0]; if (f) uploadPhoto(f); e.target.value = ''; }}/></label></div><div className="right-controls"><label className="toggle-label">Overlay <input type="checkbox" checked={showOverlay} onChange={e => setShowOverlay(e.target.checked)}/><span className="switch"/></label><button className="icon-button" title="Fullscreen" onClick={() => display.current?.requestFullscreen()}><Maximize2 size={17}/></button></div></div></section>
      <aside className="analysis-panel"><div className="panel-heading"><div><span className="section-kicker">ANALYSIS</span><h3>Detection insights</h3></div><CircleHelp size={17} className="help-icon"/></div><div className="finding-card"><div className="finding-top"><span className="finding-icon"><Crosshair size={18}/></span><span className={`finding-label ${result?.regions.length ? 'detected' : ''}`}>{result?.regions.length ? 'SUSPECTED REGION' : 'NO REGION DETECTED'}</span></div><div className="finding-number">{result?.regions.length ?? '—'} <span>{result?.regions.length === 1 ? 'region identified' : 'regions identified'}</span></div><p>{result?.regions.length ? 'Review highlighted areas in the image.' : 'Suspected regions will appear here during analysis.'}</p></div><div className="metric-list"><div className="metric-row"><div className="metric-icon green"><Activity size={18}/></div><div><span>Confidence</span><strong>{result?.regions.length ? `${Math.round(result.confidence * 100)}%` : '—'}</strong></div></div><div className="metric-row"><div className="metric-icon blue"><Clock3 size={18}/></div><div><span>Inference latency</span><strong>{result ? `${result.latency_ms} ms` : '—'}</strong></div></div><div className="metric-row"><div className="metric-icon purple"><Gauge size={18}/></div><div><span>Processing rate</span><strong>{hasPhoto ? 'N/A' : fps ? `${fps} FPS` : '—'}</strong></div></div></div>{hasPhoto && <div className="accuracy-card"><div className="region-header">REFERENCE MASK <span>{referenceName ? 'LOADED' : 'OPTIONAL'}</span></div><p>{referenceName ? referenceName : 'Add a matching binary mask to calculate Dice and IoU.'}</p><label className="control-secondary"><ImagePlus size={15}/> {referenceName ? 'Change mask' : 'Upload mask'}<input type="file" accept="image/*" hidden onChange={e => { const f = e.target.files?.[0]; if (f && photoFile.current) { setReferenceName(f.name); void analyzePhoto(photoFile.current, f); } e.target.value = ''; }}/></label>{result?.dice !== undefined && <div className="accuracy-values"><span>Dice <b>{(result.dice * 100).toFixed(1)}%</b></span><span>IoU <b>{((result.iou ?? 0) * 100).toFixed(1)}%</b></span></div>}</div>}<div className="region-list"><div className="region-header">SUSPECTED REGIONS <span>{result?.regions.length || 0}</span></div>{result?.regions.length ? result.regions.slice(0, 4).map((r, i) => <div className="region-row" key={i}><span className="region-id">{String(i + 1).padStart(2, '0')}</span><div><b>Region {i + 1}</b><small>{r.width} × {r.height} px</small></div><strong>{Math.round(r.confidence * 100)}%</strong></div>) : <p className="region-empty">No findings to display yet.</p>}</div><div className="model-info"><ShieldCheck size={16}/> Model threshold <b>{health ? `${Math.round(health.threshold * 100)}%` : '—'}</b></div></aside></div>
      {error && <div className="error-banner" role="alert">{error}<button onClick={() => setError('')}>Dismiss</button></div>}
      <footer><span>PolypVision <span className="footer-dot">•</span> AI-assisted endoscopy visualization</span><span>For research use only <span className="footer-dot">•</span> {health?.device?.toUpperCase() || 'NO DEVICE'}</span></footer></div>
    </main></div>;
}

createRoot(document.getElementById('root')!).render(<React.StrictMode><App/></React.StrictMode>);
