import React, { useEffect, useRef, useState } from 'react'
import { apiUrl } from '../config'
import {
  Bike,
  Bus,
  Camera,
  Car,
  CreditCard,
  Download,
  Flag,
  Image as ImageIcon,
  Loader2,
  Play,
  RotateCcw,
  ScanText,
  Square,
  Truck,
  Upload,
  User,
  Video as VideoIcon,
  X,
} from 'lucide-react'

function StatCard({ icon: Icon, label, value, subNote, tone = 'gold' }) {
  const iconTone =
    tone === 'green'
      ? 'bg-[#00D68F]/12 text-[#00D68F] border border-[#00D68F]/25'
      : 'bg-[#D9A441]/12 text-[#D9A441] border border-[#D9A441]/25'

  return (
    <div className="bg-[#151515] border border-[#292929] hover:bg-[#202020] hover:border-[#D9A441]/40 rounded-[10px] px-2.5 py-2 flex items-center gap-2.5 transition-colors duration-200">
      <div className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${iconTone}`}>
        <Icon className="w-4 h-4" />
      </div>
      <div className="min-w-0">
        <div className="text-[10.5px] font-medium text-[#A3A3A3] leading-tight truncate">{label}</div>
        <div className="flex items-baseline gap-1.5 mt-0.5">
          <div className="text-[19px] font-bold text-[#FFFFFF] leading-tight tabular-nums">{value ?? 0}</div>
          {subNote && <span className="text-[9.5px] font-mono text-[#D9A441] truncate">{subNote}</span>}
        </div>
      </div>
    </div>
  )
}

export default function LiveView({
  state,
  samples,
  busy,
  uploadPct,
  videoJobs,
  onCancelJob,
  onRetryJob,
  activeMode,
  setActiveMode,
  onUploadImage,
  onSelectSampleImage,
  onUploadVideo,
  onStartVideoStream,
  onStopStream,
  wsConnected,
  onSendCameraFrame,
  onResetCamera,
  onSwitchProcessingMode,
  onSelectObjectModel,
  onFlagHitl,
  onNavigateTab,
  backendStatus,
}) {
  const isBackendOnline = backendStatus === 'connected'
  const imageInputRef = useRef(null)
  const videoInputRef = useRef(null)
  const videoElemRef = useRef(null)
  const canvasRef = useRef(null)
  const camTimerRef = useRef(null)
  const camStreamRef = useRef(null)
  const camFrameIdxRef = useRef(0)

  const [selectedSampleImg, setSelectedSampleImg] = useState('dc_auto_image_000021_bMXgvtud5K.jpg')
  const [selectedVideoId, setSelectedVideoId] = useState('sample/multi_vehicle_indian_street_gt.mp4')
  const [videoTrackerOverride, setVideoTrackerOverride] = useState(null)
  const videoTracker = videoTrackerOverride ?? state?.settings?.tracker_type ?? 'bytetrack'
  const [videoStride, setVideoStride] = useState(2)
  const [camActive, setCamActive] = useState(false)
  const [camError, setCamError] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [statsScope, setStatsScope] = useState('current_frame')
  const [inspectedPlate, setInspectedPlate] = useState(null)
  const [hitlCorrection, setHitlCorrection] = useState('')
  const [hitlNotes, setHitlNotes] = useState('')

  const stopCameraStream = () => {
    if (camTimerRef.current) {
      clearInterval(camTimerRef.current)
      camTimerRef.current = null
    }
    if (camStreamRef.current) {
      camStreamRef.current.getTracks().forEach((t) => t.stop())
      camStreamRef.current = null
    }
    setCamActive(false)
  }

  useEffect(() => {
    if (samples?.videos?.length && !samples.videos.some((v) => v.id === selectedVideoId)) {
      setSelectedVideoId(samples.videos[0].id)
    }
  }, [samples, selectedVideoId])

  useEffect(() => {
    return () => {
      stopCameraStream()
    }
  }, [])

  const startCameraStream = async () => {
    setCamError('')
    setActiveMode('camera')
    if (!navigator.mediaDevices?.getUserMedia) {
      setCamError('Browser MediaDevices API unavailable in this context (requires HTTPS or localhost).')
      return
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      })
      camStreamRef.current = stream
      if (videoElemRef.current) {
        videoElemRef.current.srcObject = stream
        await videoElemRef.current.play()
      }
      camFrameIdxRef.current = 0
      setCamActive(true)

      camTimerRef.current = setInterval(() => {
        const vid = videoElemRef.current
        const cvs = canvasRef.current
        if (!vid || !cvs || vid.readyState < 2) return
        cvs.width = vid.videoWidth || 640
        cvs.height = vid.videoHeight || 480
        const ctx = cvs.getContext('2d')
        ctx.drawImage(vid, 0, 0, cvs.width, cvs.height)
        const b64 = cvs.toDataURL('image/jpeg', 0.8)
        onSendCameraFrame(b64, camFrameIdxRef.current, true)
        camFrameIdxRef.current += 1
      }, 450)
    } catch (err) {
      setCamError(err?.message || 'Camera permission denied or no webcam device detected.')
      stopCameraStream()
    }
  }

  const stats = state?.stats || {}
  const ocrTel = state?.ocr_telemetry || {}
  const detections = state?.recent_detections || []
  const plates = state?.plate_records || []
  const previews = state?.source_previews || {}
  const isProcessingVideo = state?.source_status === 'PROCESSING'

  const handleCardClick = (mode) => {
    if (mode !== 'camera' && camActive) stopCameraStream()
    if (mode !== 'video' && isProcessingVideo) onStopStream()
    setActiveMode(mode)
  }

  const handleAnyFilePicked = async (f) => {
    if (!f) return
    const lower = (f.name || '').toLowerCase()
    const isVid =
      f.type?.startsWith('video/') || /\.(mp4|avi|mov|mkv|webm)$/i.test(lower)
    if (isVid) {
      if (camActive) stopCameraStream()
      const uploaded = await onUploadVideo(f)
      if (uploaded?.video_id) {
        setSelectedVideoId(uploaded.video_id)
        onStartVideoStream(uploaded.video_id, videoTracker, videoStride, 120)
      }
    } else {
      if (camActive) stopCameraStream()
      if (isProcessingVideo) onStopStream()
      await onUploadImage(f)
    }
  }

  return (
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-y-auto lg:overflow-hidden bg-[#000000]">
      {/* Hidden webcam capture elements */}
      <video ref={videoElemRef} className="hidden" playsInline muted />
      <canvas ref={canvasRef} className="hidden" />

      {/* CENTER PANEL: Pure Black Video Stage + Graphite Control Bar + Gold/Graphite Source Strip */}
      <div className="flex-1 flex flex-col min-w-0 p-3.5 gap-3 min-h-[540px] lg:min-h-0">
        {/* Main Annotated Video / Image Stage */}
        <div
          onDragOver={(e) => {
            e.preventDefault()
            setDragOver(true)
          }}
          onDragLeave={() => setDragOver(false)}
          onDrop={(e) => {
            e.preventDefault()
            setDragOver(false)
            const dropped = e.dataTransfer?.files?.[0]
            if (dropped) handleAnyFilePicked(dropped)
          }}
          className={`relative flex-1 min-h-[300px] bg-[#000000] rounded-[12px] overflow-hidden flex items-center justify-center transition-all duration-200 shadow-sm ${
            dragOver
              ? 'border-2 border-dashed border-[#D9A441] shadow-[0_0_0_1px_rgba(217,164,65,0.25)]'
              : 'border border-[#292929]'
          }`}
        >
          {state?.annotated_frame_b64 ? (
            <img
              src={state.annotated_frame_b64}
              alt={state.source_label || 'Annotated Surveillance Feed'}
              className="w-full h-full object-contain select-none"
            />
          ) : (
            <div className="text-center text-[#A3A3A3] p-6">
              {isBackendOnline ? (
                <>
                  <Loader2 className="w-8 h-8 animate-spin mx-auto mb-2 text-[#D9A441]" />
                  <p className="text-xs">Running AI detection model on initial scene...</p>
                </>
              ) : (
                <>
                  <div className="w-10 h-10 rounded-full mx-auto mb-2 bg-[#151515] border border-[#292929] flex items-center justify-center">
                    <span className="w-3 h-3 rounded-full bg-[#EF4444]" />
                  </div>
                  <p className="text-xs font-semibold text-[#FFFFFF]">
                    {backendStatus === 'checking' ? 'Connecting to Local AI Engine...' : 'Local AI Engine Offline'}
                  </p>
                  <p className="text-[11px] text-[#737373] mt-1">
                    Start VisionGuard Local Engine on your computer (127.0.0.1) to process on your GPU/CPU.
                  </p>
                </>
              )}
            </div>
          )}

          {(busy || isProcessingVideo) && (
            <div className="absolute bottom-3 left-3 bg-[#101010]/90 backdrop-blur-sm border border-[#D9A441]/50 rounded-[8px] px-3 py-1.5 flex items-center gap-2 text-xs text-[#F0BD55] pointer-events-none shadow-md">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-[#D9A441]" />
              <span>
                {busy
                  ? uploadPct != null && uploadPct < 100
                    ? `Uploading media (${uploadPct}%)...`
                    : 'Running local GPU/CPU AI pipeline...'
                  : `Processing frame ${state.frame_idx + 1}/${state.total_frames || '?'} (annotated video streaming)...`}
              </span>
            </div>
          )}

          {/* Top-Left Minimal Video Info Overlay */}
          <div className="absolute top-3 left-3 bg-[#080808]/85 backdrop-blur-[2px] border border-[#292929] rounded-[10px] px-3 py-1.5 pointer-events-none">
            <div className="flex items-center gap-2">
              <span
                className={`w-2 h-2 rounded-full ${
                  !isBackendOnline
                    ? 'bg-[#EF4444]'
                    : isProcessingVideo
                      ? 'bg-[#D9A441] animate-pulse'
                      : 'bg-[#00D68F]'
                }`}
              />
              <span className="text-[13px] font-semibold text-[#FFFFFF] tracking-tight">
                {state?.source_label || 'Cam 01 - Image Input'}
              </span>
            </div>
            <div className="text-[11px] font-mono text-[#A3A3A3] mt-0.5 flex items-center gap-2">
              <span>{state?.timestamp || '--'}</span>
              {state?.image_width > 0 && (
                <span className="text-[#737373]">
                  • {state.image_width}×{state.image_height}
                </span>
              )}
            </div>
          </div>

          {/* Top-Right LIVE / PROCESSING / OFFLINE Status Pill */}
          <div className="absolute top-3 right-3 bg-[#080808]/90 backdrop-blur-[2px] border border-[#292929] rounded-full px-3 py-1 flex items-center gap-2 text-[11px] font-semibold tracking-wider pointer-events-none">
            <span
              className={`w-2 h-2 rounded-full ${
                !isBackendOnline
                  ? backendStatus === 'checking'
                    ? 'bg-[#D9A441]'
                    : 'bg-[#EF4444]'
                  : isProcessingVideo
                    ? 'bg-[#D9A441] animate-ping'
                    : camActive
                      ? 'bg-[#00D68F] animate-pulse'
                      : 'bg-[#00D68F]'
              }`}
            />
            <span
              className={
                !isBackendOnline
                  ? backendStatus === 'checking'
                    ? 'text-[#F0BD55]'
                    : 'text-[#EF4444]'
                  : isProcessingVideo
                    ? 'text-[#F0BD55]'
                    : 'text-[#00D68F]'
              }
            >
              {!isBackendOnline
                ? backendStatus === 'checking'
                  ? 'CONNECTING'
                  : 'OFFLINE'
                : isProcessingVideo
                  ? `PROCESSING ${state.frame_idx + 1}/${state.total_frames || '?'}`
                  : 'LIVE'}
            </span>
            {isBackendOnline && state?.fps > 0 && (
              <span className="text-[#FFFFFF] font-mono pl-1.5 border-l border-[#292929]">
                {state.fps.toFixed(1)} FPS
              </span>
            )}
          </div>
        </div>

        {/* Graphite + Gold Pipeline Control Strip */}
        <div className="bg-[#101010] border border-[#292929] rounded-[12px] px-3 py-2 flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex flex-wrap items-center gap-2">
            <label
              className={`inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-[8px] cursor-pointer transition-colors duration-200 ${
                activeMode === 'image'
                  ? 'bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] font-semibold shadow-sm'
                  : 'bg-[#151515] hover:bg-[#202020] text-[#FFFFFF] border border-[#292929] hover:border-[#D9A441]/50 font-medium'
              } ${busy ? 'opacity-60 pointer-events-none' : ''}`}
            >
              {busy && activeMode === 'image' ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <ImageIcon className="w-3.5 h-3.5" />
              )}
              <span>Upload Photo</span>
              <input
                ref={imageInputRef}
                type="file"
                accept="image/*,.jpg,.jpeg,.png,.webp,.bmp,.jfif,.tif,.tiff,.heic,.heif"
                className="sr-only"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleAnyFilePicked(f)
                  e.target.value = ''
                }}
              />
            </label>

            <label
              className={`inline-flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-[8px] cursor-pointer transition-colors duration-200 ${
                activeMode === 'video'
                  ? 'bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] font-semibold shadow-sm'
                  : 'bg-[#151515] hover:bg-[#202020] text-[#FFFFFF] border border-[#292929] hover:border-[#D9A441]/50 font-medium'
              } ${busy ? 'opacity-60 pointer-events-none' : ''}`}
            >
              {busy && activeMode === 'video' ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Upload className="w-3.5 h-3.5" />
              )}
              <span>Upload Video</span>
              <input
                ref={videoInputRef}
                type="file"
                accept="video/*,.mp4,.avi,.mov,.mkv,.webm"
                className="sr-only"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleAnyFilePicked(f)
                  e.target.value = ''
                }}
              />
            </label>

            {activeMode === 'image' && (
              <>
                <select
                  value={selectedSampleImg}
                  onChange={(e) => setSelectedSampleImg(e.target.value)}
                  className="bg-[#151515] border border-[#292929] hover:border-[#404040] focus:border-[#D9A441] text-xs text-[#FFFFFF] rounded-[8px] px-2.5 py-1.5 max-w-[190px]"
                >
                  {(samples?.images || [selectedSampleImg]).map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => onSelectSampleImage(selectedSampleImg)}
                  className="inline-flex items-center gap-1.5 bg-[#151515] hover:bg-[#202020] border border-[#292929] hover:border-[#D9A441]/60 text-[#FFFFFF] text-xs font-medium px-2.5 py-1.5 rounded-[8px] transition-colors duration-200"
                >
                  <Play className="w-3.5 h-3.5 text-[#D9A441]" />
                  Run Sample
                </button>
              </>
            )}

            {activeMode === 'video' && (
              <>
                <select
                  value={selectedVideoId}
                  onChange={(e) => setSelectedVideoId(e.target.value)}
                  className="bg-[#151515] border border-[#292929] hover:border-[#404040] focus:border-[#D9A441] text-xs text-[#FFFFFF] rounded-[8px] px-2.5 py-1.5 max-w-[170px]"
                >
                  {(samples?.videos?.length
                    ? samples.videos
                    : [{ id: 'sample/multi_vehicle_indian_street_gt.mp4', name: 'multi_vehicle_indian_street_gt.mp4' }]
                  ).map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
                <select
                  value={videoTracker}
                  onChange={(e) => setVideoTrackerOverride(e.target.value)}
                  className="bg-[#151515] border border-[#292929] hover:border-[#404040] focus:border-[#D9A441] text-xs text-[#FFFFFF] rounded-[8px] px-2.5 py-1.5"
                >
                  <option value="bytetrack">ByteTrack</option>
                  <option value="botsort">BoT-SORT</option>
                </select>
                <select
                  value={videoStride}
                  onChange={(e) => setVideoStride(Number(e.target.value))}
                  title="Frame stride (higher = faster streaming)"
                  className="bg-[#151515] border border-[#292929] hover:border-[#404040] focus:border-[#D9A441] text-xs text-[#FFFFFF] rounded-[8px] px-2.5 py-1.5"
                >
                  <option value={1}>Stride 1x</option>
                  <option value={2}>Stride 2x</option>
                  <option value={4}>Stride 4x</option>
                </select>
                {!isProcessingVideo ? (
                  <button
                    type="button"
                    disabled={!wsConnected}
                    onClick={() => onStartVideoStream(selectedVideoId, videoTracker, videoStride, 120)}
                    className="inline-flex items-center gap-1.5 bg-[#D9A441] hover:bg-[#F0BD55] disabled:opacity-50 text-[#000000] text-xs font-semibold px-3 py-1.5 rounded-[8px] transition-colors duration-200 shadow-sm"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Stream
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={onStopStream}
                    className="inline-flex items-center gap-1.5 bg-[#EF4444] hover:bg-red-500 text-white text-xs font-semibold px-3 py-1.5 rounded-[8px] transition-colors duration-200"
                  >
                    <Square className="w-3.5 h-3.5" />
                    Stop
                  </button>
                )}
                {state?.output_video_url && (
                  <a
                    href={apiUrl(state.output_video_url)}
                    download
                    className="inline-flex items-center gap-1.5 bg-[#151515] hover:bg-[#202020] border border-[#D9A441]/50 text-[#F0BD55] text-xs font-medium px-2.5 py-1.5 rounded-[8px] transition-colors duration-200"
                  >
                    <Download className="w-3.5 h-3.5" />
                    MP4
                  </a>
                )}
              </>
            )}

            {activeMode === 'camera' && (
              <>
                {!camActive ? (
                  <button
                    type="button"
                    disabled={!wsConnected}
                    onClick={startCameraStream}
                    className="inline-flex items-center gap-1.5 bg-[#D9A441] hover:bg-[#F0BD55] disabled:opacity-50 text-[#000000] text-xs font-semibold px-3 py-1.5 rounded-[8px] transition-colors duration-200 shadow-sm"
                  >
                    <Camera className="w-3.5 h-3.5" />
                    Start Camera
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={stopCameraStream}
                    className="inline-flex items-center gap-1.5 bg-[#EF4444] hover:bg-red-500 text-white text-xs font-semibold px-3 py-1.5 rounded-[8px] transition-colors duration-200"
                  >
                    <Square className="w-3.5 h-3.5" />
                    Stop Camera
                  </button>
                )}
                <button
                  type="button"
                  onClick={onResetCamera}
                  className="inline-flex items-center gap-1.5 bg-[#151515] hover:bg-[#202020] border border-[#292929] hover:border-[#D9A441]/50 text-[#FFFFFF] text-xs font-medium px-2.5 py-1.5 rounded-[8px] transition-colors duration-200"
                >
                  <RotateCcw className="w-3.5 h-3.5 text-[#D9A441]" />
                  Reset IDs
                </button>
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Object Detector Model Selection */}
            <select
              aria-label="Object detector model"
              value={state?.settings?.object_model || 'auto'}
              disabled={busy || isProcessingVideo}
              onChange={(e) => onSelectObjectModel?.(e.target.value)}
              title="Select detection model: YOLO26n (Existing), UVH-26 YOLOv11-S, or Dual Detector"
              className="bg-[#151515] border border-[#D9A441]/45 hover:border-[#F0BD55] focus:border-[#D9A441] text-[11px] font-medium text-[#F0BD55] rounded-[8px] px-2.5 py-1.5 max-w-[205px] disabled:opacity-50"
            >
              <option value="auto">YOLO26n (Existing)</option>
              <option value="uvh26">UVH-26 YOLOv11-S</option>
              <option value="uvh26_dual">Dual Detector (UVH-26 + YOLO26n)</option>
              {!['auto', 'uvh26', 'uvh26_dual'].includes(state?.settings?.object_model || 'auto') && (
                <option value={state?.settings?.object_model}>
                  {state?.hardware?.active_model || state?.settings?.object_model}
                </option>
              )}
            </select>

            {/* Accuracy / Balanced / Real-Time Pipeline Selector */}
            <div className="inline-flex bg-[#080808] border border-[#292929] rounded-[8px] p-0.5 text-[11px]">
              {[
                { key: 'accuracy', label: 'Accuracy' },
                { key: 'balanced', label: 'Balanced' },
                { key: 'realtime', label: 'Real-Time' },
              ].map((m) => {
                const curMode = state?.processing_mode || state?.settings?.processing_mode || 'balanced'
                const active = curMode === m.key
                return (
                  <button
                    key={m.key}
                    type="button"
                    disabled={busy || isProcessingVideo}
                    onClick={() => onSwitchProcessingMode?.(m.key)}
                    className={`px-2.5 py-1 rounded-[6px] transition-colors duration-200 ${
                      active
                        ? 'bg-[#D9A441] text-[#000000] font-semibold'
                        : 'text-[#A3A3A3] hover:text-[#FFFFFF] hover:bg-[#202020]'
                    }`}
                  >
                    {m.label}
                  </button>
                )
              })}
            </div>

            <button
              type="button"
              onClick={() => onNavigateTab('settings')}
              title={
                !isBackendOnline
                  ? 'Local AI Engine is disconnected — click to inspect connection & hardware status'
                  : state?.hardware?.fallback_reason || state?.hardware?.device_name || 'Inspect Local Hardware Settings'
              }
              className={`inline-flex items-center gap-1.5 text-[10.5px] font-mono px-2.5 py-1 rounded-[8px] border transition-colors duration-200 ${
                !isBackendOnline
                  ? 'bg-[#EF4444]/15 text-[#EF4444] border-[#EF4444]/40 hover:bg-[#EF4444]/20'
                  : state?.hardware?.fallback_used
                    ? 'bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/40'
                    : state?.hardware?.active_backend === 'INTEL_GPU' || state?.hardware?.active_backend === 'CUDA'
                      ? 'bg-[#00D68F]/10 text-[#00D68F] border-[#00D68F]/40 hover:bg-[#00D68F]/15'
                      : 'bg-[#151515] text-[#A3A3A3] border-[#292929] hover:border-[#D9A441]/50 hover:text-[#FFFFFF]'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  !isBackendOnline
                    ? 'bg-[#EF4444]'
                    : state?.hardware?.fallback_used
                      ? 'bg-[#F59E0B]'
                      : state?.hardware?.active_backend === 'INTEL_GPU' || state?.hardware?.active_backend === 'CUDA'
                        ? 'bg-[#00D68F]'
                        : 'bg-[#737373]'
                }`}
              />
              <span>
                {!isBackendOnline
                  ? backendStatus === 'checking'
                    ? 'Checking Engine...'
                    : 'Backend Offline'
                  : `HW: ${state?.hardware?.active_backend || state?.hardware?.requested_backend || 'CPU'}`}
              </span>
            </button>

            <span className="text-[11px] text-[#A3A3A3] font-mono">
              {camError ? (
                <span className="text-[#F59E0B]">{camError}</span>
              ) : state?.stage_timings_ms ? (
                `Obj ${state.stage_timings_ms.obj_det_ms}ms • Plate ${state.stage_timings_ms.plate_det_ms}ms • OCR ${state.stage_timings_ms.ocr_ms}ms`
              ) : (
                `Latency: ${state?.latency_ms ?? 0}ms`
              )}
            </span>
          </div>

          {/* Model Status Strip: Active Model, Architecture, Device, Latency, Det FPS, Loading Status */}
          <div className="w-full pt-1.5 mt-0.5 border-t border-[#292929]/80 flex flex-wrap items-center justify-between gap-x-4 gap-y-1 text-[10.5px]">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="text-[#737373]">
                Active Model:{' '}
                <span className="text-[#F0BD55] font-semibold">
                  {isBackendOnline ? state?.hardware?.active_model || 'YOLO26n (Existing)' : 'Unavailable (Offline)'}
                </span>
              </span>
              <span className="text-[#737373]">
                Arch:{' '}
                <span className="text-[#FFFFFF] font-mono">
                  {isBackendOnline ? state?.hardware?.model_architecture || 'YOLO26n' : '--'}
                </span>
              </span>
              <span className="text-[#737373]">
                Device:{' '}
                <span className={isBackendOnline ? 'text-[#FFFFFF] font-mono' : 'text-[#EF4444] font-mono'}>
                  {isBackendOnline
                    ? state?.hardware?.object_detector_device || state?.hardware?.active_backend || 'CPU'
                    : 'Offline (No Local GPU/CPU)'}
                </span>
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 font-mono">
              <span className="text-[#737373]">
                Latency:{' '}
                <span className="text-[#FFFFFF]">
                  {isBackendOnline ? `${state?.stage_timings_ms?.obj_det_ms ?? state?.latency_ms ?? 0}ms` : '--'}
                </span>
              </span>
              <span className="text-[#737373]">
                Det FPS:{' '}
                <span className={isBackendOnline ? 'text-[#00D68F]' : 'text-[#737373]'}>
                  {!isBackendOnline
                    ? '0.0'
                    : state?.stage_timings_ms?.obj_det_ms > 0
                      ? `${(1000 / state.stage_timings_ms.obj_det_ms).toFixed(1)}`
                      : state?.fps > 0
                        ? state.fps.toFixed(1)
                        : '0.0'}
                </span>
              </span>
              <span className="text-[#737373]">
                Status:{' '}
                <span
                  className={
                    !isBackendOnline
                      ? 'text-[#EF4444]'
                      : busy
                        ? 'text-[#D9A441]'
                        : state?.hardware?.fallback_used
                          ? 'text-[#F59E0B]'
                          : 'text-[#00D68F]'
                  }
                >
                  {!isBackendOnline
                    ? 'Backend Offline'
                    : busy
                      ? 'Loading Model...'
                      : state?.hardware?.model_loading_status || 'Loaded • Verified'}
                </span>
              </span>
            </div>
          </div>

          {videoJobs && videoJobs.length > 0 && (
            <div className="w-full pt-1.5 mt-0.5 border-t border-[#292929]/80 flex flex-wrap items-center justify-between gap-2 text-[10.5px]">
              {(() => {
                const j = videoJobs[0]
                return (
                  <>
                    <span className="text-[#A3A3A3] font-mono">
                      Latest Job <span className="text-[#F0BD55]">{j.job_id}</span>: {j.status.toUpperCase()} ({j.progress_pct ?? 0}%)
                    </span>
                    <div className="flex items-center gap-2">
                      {(j.status === 'queued' || j.status === 'running') && (
                        <button
                          type="button"
                          onClick={() => onCancelJob?.(j.job_id)}
                          className="px-2 py-0.5 rounded bg-[#EF4444]/85 hover:bg-[#EF4444] text-white font-semibold"
                        >
                          Cancel Job
                        </button>
                      )}
                      {(j.status === 'failed' || j.status === 'canceled' || j.status === 'interrupted') && (
                        <button
                          type="button"
                          onClick={() => onRetryJob?.(j.job_id)}
                          className="px-2 py-0.5 rounded bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] font-semibold"
                        >
                          Retry
                        </button>
                      )}
                      {j.status === 'completed' && j.output_download_url && (
                        <a
                          href={apiUrl(j.output_download_url)}
                          download
                          className="px-2 py-0.5 rounded bg-[#00D68F]/15 border border-[#00D68F]/40 text-[#00D68F] font-semibold"
                        >
                          Download Result
                        </a>
                      )}
                    </div>
                  </>
                )
              })()}
            </div>
          )}
        </div>

        {/* BOTTOM SOURCE PREVIEW STRIP */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3 shrink-0 sm:h-[104px]">
          {[
            {
              key: 'image',
              title: 'Image Input',
              sub: 'JPG / JPEG / PNG / WebP',
              icon: ImageIcon,
            },
            {
              key: 'video',
              title: 'Uploaded Video',
              sub: 'MP4 / AVI / MOV',
              icon: VideoIcon,
            },
            {
              key: 'camera',
              title: 'Live Camera',
              sub: camActive ? 'Streaming Webcam' : 'Browser Webcam',
              icon: Camera,
            },
          ].map((card) => {
            const Icon = card.icon
            const isSelected = activeMode === card.key
            const previewUrl = previews[card.key]?.preview_b64
            const isLiveCard =
              (card.key === 'image' && state?.source_mode === 'image') ||
              (card.key === 'video' && (state?.source_mode === 'video' || isProcessingVideo)) ||
              (card.key === 'camera' && camActive)

            return (
              <button
                key={card.key}
                type="button"
                onClick={() => handleCardClick(card.key)}
                className={`group relative rounded-[10px] overflow-hidden text-left flex flex-col justify-between bg-[#101010] transition-all duration-200 h-[96px] sm:h-full ${
                  isSelected
                    ? 'border-2 border-[#D9A441] shadow-[0_0_0_1px_rgba(217,164,65,0.25)]'
                    : 'border border-[#292929] hover:border-[#525252]'
                }`}
              >
                <div className="relative flex-1 min-h-0 w-full bg-[#080808] overflow-hidden flex items-center justify-center">
                  {previewUrl ? (
                    <img
                      src={previewUrl}
                      alt={card.title}
                      className="w-full h-full object-cover opacity-85 group-hover:opacity-100 transition-opacity duration-200"
                    />
                  ) : (
                    <div className="flex flex-col items-center justify-center text-[#737373]">
                      <Icon className="w-5 h-5 mb-1 text-[#A3A3A3]" />
                      <span className="text-[10px]">{card.sub}</span>
                    </div>
                  )}
                </div>

                <div className="w-full bg-[#101010] px-2.5 py-1.5 flex items-center justify-between border-t border-[#292929]">
                  <span className="flex items-center gap-1.5 text-[11px] font-medium text-[#FFFFFF] truncate">
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${
                        isLiveCard ? 'bg-[#00D68F]' : isSelected ? 'bg-[#D9A441]' : 'bg-[#737373]'
                      }`}
                    />
                    {card.title}
                  </span>
                  <span
                    className={`text-[10px] font-mono truncate ml-2 ${
                      card.key === state?.source_mode ? 'text-[#00D68F]' : 'text-[#737373]'
                    }`}
                  >
                    {card.key === state?.source_mode ? 'ACTIVE' : 'READY'}
                  </span>
                </div>
              </button>
            )
          })}
        </div>
      </div>

      {/* RIGHT PANEL: Graphite Stat Cards + Recent Detections + Gold/Green ANPR Section */}
      <aside className="w-full lg:w-[356px] xl:w-[382px] shrink-0 bg-[#080808] border-t lg:border-t-0 lg:border-l border-[#292929] flex flex-col overflow-y-auto p-3.5 gap-3">
        {/* Live Statistics Grid */}
        <div className="flex flex-col gap-2 shrink-0">
          <div className="flex items-center justify-between">
            <h2 className="text-[12.5px] font-semibold text-[#A3A3A3] uppercase tracking-wider">Live Statistics</h2>
            <div className="inline-flex bg-[#101010] border border-[#292929] rounded-[8px] p-0.5 text-[10px]">
              <button
                type="button"
                onClick={() => setStatsScope('current_frame')}
                className={`px-2 py-0.5 rounded-[6px] transition-colors duration-200 ${
                  statsScope === 'current_frame'
                    ? 'bg-[#D9A441] text-[#000000] font-semibold'
                    : 'text-[#A3A3A3] hover:text-[#FFFFFF]'
                }`}
              >
                Current Frame
              </button>
              <button
                type="button"
                onClick={() => setStatsScope('cumulative_unique')}
                className={`px-2 py-0.5 rounded-[6px] transition-colors duration-200 ${
                  statsScope === 'cumulative_unique'
                    ? 'bg-[#D9A441] text-[#000000] font-semibold'
                    : 'text-[#A3A3A3] hover:text-[#FFFFFF]'
                }`}
              >
                Unique Tracked
              </button>
            </div>
          </div>

          {(() => {
            const scoped = state?.stats_breakdown?.[statsScope] || stats
            return (
              <div className="grid grid-cols-2 gap-2">
                <StatCard icon={User} label="People" value={scoped.people ?? 0} />
                <StatCard
                  icon={Car}
                  label="Vehicles"
                  value={scoped.vehicles ?? 0}
                  subNote={scoped.three_wheelers > 0 ? `${scoped.three_wheelers} 3W` : undefined}
                />
                <StatCard icon={Car} label="Cars" value={scoped.cars ?? 0} />
                <StatCard icon={Bike} label="Motorcycles" value={scoped.motorcycles ?? 0} />
                <StatCard icon={Bus} label="Buses" value={scoped.buses ?? 0} />
                <StatCard icon={Truck} label="Trucks" value={scoped.trucks ?? 0} />
                <StatCard icon={Bike} label="Bicycles" value={scoped.bicycles ?? 0} />
                <StatCard icon={ScanText} label="Number Plates" value={scoped.number_plates ?? 0} tone="green" />
              </div>
            )
          })()}
        </div>

        {/* Recent Detections */}
        <div className="flex flex-col gap-2 shrink-0">
          <div className="flex items-center justify-between">
            <h2 className="text-[13.5px] font-semibold text-[#FFFFFF]">Recent Detections</h2>
            <button
              type="button"
              onClick={() => onNavigateTab('vehicles')}
              className="text-[11px] font-medium text-[#D9A441] hover:text-[#F0BD55] transition-colors duration-200"
            >
              View All →
            </button>
          </div>

          <div className="space-y-2 max-h-[210px] overflow-y-auto pr-0.5">
            {detections.length === 0 ? (
              <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-3 text-xs text-[#A3A3A3] text-center">
                No detections in current frame yet.
              </div>
            ) : (
              detections.slice(0, 8).map((det) => (
                <div
                  key={det.id}
                  className="group bg-[#151515] border border-[#292929] hover:bg-[#202020] hover:border-[#D9A441]/40 rounded-[10px] p-2 flex items-center gap-2.5 transition-colors duration-200"
                >
                  {det.thumbnail_b64 ? (
                    <img
                      src={det.thumbnail_b64}
                      alt={det.class_name}
                      className="w-10 h-10 rounded-[8px] object-cover border border-[#292929] shrink-0 bg-[#000000]"
                    />
                  ) : (
                    <div className="w-10 h-10 rounded-[8px] bg-[#101010] border border-[#292929] flex items-center justify-center shrink-0 text-[#737373]">
                      <Car className="w-4 h-4" />
                    </div>
                  )}

                  <div className="flex-1 min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-[12.5px] font-semibold text-[#FFFFFF] truncate">
                        {det.class_name}
                      </span>
                      {det.track_id !== null && det.track_id !== undefined && (
                        <span className="text-[10px] font-mono bg-[#D9A441]/15 text-[#F0BD55] border border-[#D9A441]/35 px-1.5 py-0.2 rounded">
                          ID:{det.track_id}
                        </span>
                      )}
                    </div>
                    <div className="text-[10.5px] text-[#A3A3A3] truncate">{det.source_name}</div>
                    <div className="text-[10px] font-mono text-[#737373]">{det.time_only}</div>
                  </div>

                  <button
                    type="button"
                    title="Flag detection for HITL review"
                    onClick={() =>
                      onFlagHitl?.({
                        item_type: 'object',
                        item_id: det.id,
                        suggested_label: det.raw_class || det.class_name,
                        bbox_xyxy: det.bbox_xyxy || [],
                        source_name: det.source_name || '',
                        notes: 'Flagged from Live Detections panel',
                      })
                    }
                    className="opacity-0 group-hover:opacity-100 p-1 rounded-[6px] hover:bg-[#292929] text-[#737373] hover:text-[#D9A441] transition-all duration-200"
                  >
                    <Flag className="w-3.5 h-3.5" />
                  </button>

                  <span className="px-2 py-0.5 rounded-[6px] text-[11px] font-semibold border tabular-nums shrink-0 bg-[#00D68F]/15 text-[#00D68F] border-[#00D68F]/40">
                    {Number(det.confidence).toFixed(2)}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>

        {/* Lower-Right Number Plate Recognition Section */}
        <div className="flex flex-col gap-2 pt-2.5 border-t border-[#292929] flex-1 min-h-[175px]">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[13.5px] font-semibold text-[#FFFFFF] flex items-center gap-1.5 truncate">
              <CreditCard className="w-4 h-4 text-[#D9A441] shrink-0" />
              <span className="truncate">Number Plate Recognition</span>
            </h2>
            <div className="flex items-center gap-2 shrink-0">
              <a
                href={apiUrl('/api/export/csv')}
                download="visionguard_detections.csv"
                className="text-[10.5px] font-semibold text-[#D9A441] hover:text-[#F0BD55] border border-[#D9A441]/40 bg-[#D9A441]/10 hover:bg-[#D9A441]/20 rounded-[6px] px-1.5 py-0.5 inline-flex items-center gap-1 transition-colors duration-200"
              >
                <Download className="w-3 h-3" />
                CSV
              </a>
              <button
                type="button"
                onClick={() => onNavigateTab('plates')}
                className="text-[11px] font-medium text-[#D9A441] hover:text-[#F0BD55] transition-colors duration-200"
              >
                View All →
              </button>
            </div>
          </div>

          <div className="bg-[#101010] border border-[#292929] rounded-[10px] px-2.5 py-2 text-[10px] grid grid-cols-3 gap-x-2 gap-y-1 text-[#A3A3A3] shrink-0">
            <div>
              <span className="text-[#737373]">Det / Att / Uniq: </span>
              <span className="font-mono text-[#FFFFFF]">
                {ocrTel.total_plate_detections ?? 0}/{ocrTel.total_ocr_attempts ?? 0}/{ocrTel.unique_plates_processed ?? 0}
              </span>
            </div>
            <div>
              <span className="text-[#737373]">Avg / P95: </span>
              <span className="font-mono text-[#F0BD55]">
                {ocrTel.avg_ocr_ms != null ? `${ocrTel.avg_ocr_ms}ms` : 'N/A'} /{' '}
                {ocrTel.p95_ocr_ms != null ? `${ocrTel.p95_ocr_ms}ms` : 'N/A'}
              </span>
            </div>
            <div>
              <span className="text-[#737373]">Cache / Retry: </span>
              <span className="font-mono text-[#00D68F]">
                {ocrTel.cached_ocr_hits ?? 0} / {ocrTel.ocr_retries ?? 0}
              </span>
            </div>
            <div className="col-span-2 truncate">
              <span className="text-[#737373]">OCR Engine: </span>
              <span className="font-mono text-[#D9A441]">{ocrTel.ocr_backend || state?.hardware?.ocr_device || 'Unavailable'}</span>
            </div>
            <div>
              <span className="text-[#737373]">Success: </span>
              <span className="font-mono text-[#00D68F]">
                {ocrTel.ocr_success_rate != null ? `${(ocrTel.ocr_success_rate * 100).toFixed(0)}%` : 'N/A'}
              </span>
            </div>
          </div>

          <div className="space-y-2 overflow-y-auto pr-0.5 flex-1">
            {plates.length === 0 ? (
              <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-3 text-xs text-[#A3A3A3] text-center">
                No license plates localized in the current view.
              </div>
            ) : (
              plates.map((p) => {
                const recStatus =
                  p.recognition_status ||
                  (p.status === 'OK' ? 'Confirmed' : p.status === 'LOW_CONFIDENCE' ? 'Uncertain' : 'Unreadable')
                return (
                  <button
                    key={p.id}
                    type="button"
                    onClick={() => {
                      setInspectedPlate(p)
                      setHitlCorrection(p.plate_text || p.raw_text || '')
                      setHitlNotes('')
                    }}
                    className="w-full text-left bg-[#151515] border border-[#292929] hover:bg-[#202020] hover:border-[#D9A441]/50 rounded-[10px] p-2 flex items-center gap-2.5 transition-colors duration-200"
                  >
                    {p.thumbnail_b64 ? (
                      <img
                        src={p.thumbnail_b64}
                        alt={p.plate_text || recStatus}
                        className="w-[74px] h-10 rounded-[6px] object-contain bg-[#000000] border border-[#292929] shrink-0"
                      />
                    ) : (
                      <div className="w-[74px] h-10 rounded-[6px] bg-[#101010] border border-[#292929] flex items-center justify-center text-[10px] text-[#737373] shrink-0">
                        NO CROP
                      </div>
                    )}

                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {p.plate_text ? (
                          <span className="text-[13px] font-mono font-bold tracking-wider text-[#FFFFFF]">
                            {p.plate_text}
                          </span>
                        ) : (
                          <span className="text-[11px] font-semibold text-[#F59E0B]">
                            {p.raw_text ? `[${p.raw_text}]` : 'Unreadable Plate'}
                          </span>
                        )}
                        <span
                          className={`text-[9.5px] font-semibold px-1.5 py-0.2 rounded border ${
                            recStatus === 'Confirmed'
                              ? 'bg-[#00D68F]/15 text-[#00D68F] border-[#00D68F]/35'
                              : recStatus === 'Uncertain'
                                ? 'bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/35'
                                : 'bg-[#202020] text-[#A3A3A3] border-[#292929]'
                          }`}
                        >
                          {recStatus}
                        </span>
                      </div>
                      <div className="text-[10.5px] text-[#A3A3A3] truncate mt-0.5">
                        {p.vehicle_track_id !== null && p.vehicle_track_id !== undefined
                          ? `Track #${p.vehicle_track_id} (${p.vehicle_class})`
                          : `Detected (${p.vehicle_class})`}
                      </div>
                      <div className="text-[10px] font-mono text-[#737373]">{p.time_only} • Click to inspect</div>
                    </div>

                    <span
                      className={`px-2 py-0.5 rounded-[6px] text-[11px] font-semibold border tabular-nums shrink-0 ${
                        recStatus === 'Confirmed'
                          ? 'bg-[#00D68F]/15 text-[#00D68F] border-[#00D68F]/40'
                          : recStatus === 'Uncertain'
                            ? 'bg-[#F59E0B]/15 text-[#F59E0B] border-[#F59E0B]/40'
                            : 'bg-[#202020] text-[#A3A3A3] border-[#292929]'
                      }`}
                    >
                      {Number(p.ocr_confidence).toFixed(2)}
                    </span>
                  </button>
                )
              })
            )}
          </div>
        </div>
      </aside>

      {/* Plate Inspector & HITL Flag Modal */}
      {inspectedPlate && (
        <div className="fixed inset-0 z-50 bg-black/80 backdrop-blur-[2px] flex items-center justify-center p-4" onClick={() => setInspectedPlate(null)}>
          <div
            className="w-full max-w-md bg-[#101010] border border-[#292929] rounded-[12px] p-4 space-y-3 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[#292929] pb-2.5">
              <div className="flex items-center gap-2">
                <CreditCard className="w-4 h-4 text-[#D9A441]" />
                <h3 className="text-sm font-bold text-[#FFFFFF]">Plate Crop Inspector &amp; HITL Flagging</h3>
              </div>
              <button type="button" onClick={() => setInspectedPlate(null)} className="text-[#A3A3A3] hover:text-[#FFFFFF]">
                <X className="w-4 h-4" />
              </button>
            </div>

            {inspectedPlate.thumbnail_b64 && (
              <div className="bg-[#000000] rounded-[10px] border border-[#292929] p-2 flex items-center justify-center">
                <img
                  src={inspectedPlate.thumbnail_b64}
                  alt="Inspected plate"
                  className="max-h-40 object-contain"
                />
              </div>
            )}

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="bg-[#151515] border border-[#292929] rounded-[8px] p-2">
                <div className="text-[10px] text-[#A3A3A3]">Recognized Text</div>
                <div className="font-mono font-bold text-[#FFFFFF] mt-0.5">{inspectedPlate.plate_text || '--'}</div>
              </div>
              <div className="bg-[#151515] border border-[#292929] rounded-[8px] p-2">
                <div className="text-[10px] text-[#A3A3A3]">Status &amp; OCR Conf</div>
                <div className="font-semibold text-[#FFFFFF] mt-0.5">
                  {inspectedPlate.recognition_status || inspectedPlate.status} • {(inspectedPlate.ocr_confidence * 100).toFixed(1)}%
                </div>
              </div>
              <div className="bg-[#151515] border border-[#292929] rounded-[8px] p-2">
                <div className="text-[10px] text-[#A3A3A3]">Raw Engine Output</div>
                <div className="font-mono text-[#FFFFFF] mt-0.5 truncate">{inspectedPlate.raw_text || '--'}</div>
              </div>
              <div className="bg-[#151515] border border-[#292929] rounded-[8px] p-2">
                <div className="text-[10px] text-[#A3A3A3]">Validation / Normalization</div>
                <div className="font-mono text-[#FFFFFF] mt-0.5 truncate">
                  {inspectedPlate.validation_reason || '--'}
                  {inspectedPlate.syntax_repaired ? ' (repaired)' : ''}
                </div>
              </div>
              <div className="bg-[#151515] border border-[#292929] rounded-[8px] p-2 col-span-2">
                <div className="text-[10px] text-[#A3A3A3]">Blur Variance / Det Conf</div>
                <div className="font-mono text-[#FFFFFF] mt-0.5">
                  {inspectedPlate.blur_score ?? '--'} • {(inspectedPlate.det_confidence * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="border-t border-[#292929] pt-2.5 space-y-2">
              <div className="text-[11px] font-semibold text-[#A3A3A3]">
                Queue Correction into Controlled HITL Review (Settings tab)
              </div>
              <input
                type="text"
                value={hitlCorrection}
                onChange={(e) => setHitlCorrection(e.target.value)}
                placeholder="Corrected plate string (e.g. KA01AB1234)"
                className="w-full bg-[#080808] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-2.5 py-1.5 text-xs font-mono text-[#FFFFFF] placeholder-[#737373]"
              />
              <input
                type="text"
                value={hitlNotes}
                onChange={(e) => setHitlNotes(e.target.value)}
                placeholder="Optional note (e.g. blur, glare, partial box)"
                className="w-full bg-[#080808] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-2.5 py-1.5 text-xs text-[#FFFFFF] placeholder-[#737373]"
              />
              <button
                type="button"
                onClick={async () => {
                  const ok = await onFlagHitl?.({
                    item_type: 'plate',
                    item_id: inspectedPlate.id,
                    suggested_label: 'number_plate',
                    ocr_text: hitlCorrection,
                    bbox_xyxy: inspectedPlate.bbox_xyxy || [],
                    source_name: inspectedPlate.source_name || '',
                    notes: hitlNotes || 'Flagged via Plate Inspector modal',
                  })
                  if (ok) setInspectedPlate(null)
                }}
                className="w-full bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] text-xs font-semibold py-2 rounded-[8px] inline-flex items-center justify-center gap-1.5 transition-colors duration-200"
              >
                <Flag className="w-3.5 h-3.5" />
                Submit to Human Review Queue
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
