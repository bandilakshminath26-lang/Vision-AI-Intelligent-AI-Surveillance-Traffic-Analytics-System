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

const BADGE_CLASSES_BY_CLASS = {
  0: 'bg-emerald-500/20 text-emerald-400 border-emerald-500/40',
  1: 'bg-amber-500/20 text-amber-400 border-amber-500/40',
  2: 'bg-blue-500/20 text-blue-400 border-blue-500/40',
  3: 'bg-yellow-500/20 text-yellow-300 border-yellow-500/40',
  5: 'bg-red-500/20 text-red-400 border-red-500/40',
  7: 'bg-purple-500/20 text-purple-300 border-purple-500/40',
}

function StatCard({ icon: Icon, label, value, iconBg, iconColor }) {
  return (
    <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg px-2.5 py-2 flex items-center gap-2.5">
      <div className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${iconBg}`}>
        <Icon className={`w-4 h-4 ${iconColor}`} />
      </div>
      <div className="min-w-0">
        <div className="text-[10.5px] font-medium text-slate-400 leading-tight truncate">{label}</div>
        <div className="text-[19px] font-bold text-white leading-tight tabular-nums mt-0.5">{value ?? 0}</div>
      </div>
    </div>
  )
}

export default function LiveView({
  state,
  samples,
  busy,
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
  onFlagHitl,
  onNavigateTab,
}) {
  const imageInputRef = useRef(null)
  const videoInputRef = useRef(null)
  const videoElemRef = useRef(null)
  const canvasRef = useRef(null)
  const camTimerRef = useRef(null)
  const camStreamRef = useRef(null)
  const camFrameIdxRef = useRef(0)

  const [selectedSampleImg, setSelectedSampleImg] = useState('dc_auto_image_000021_bMXgvtud5K.jpg')
  const [selectedVideoId, setSelectedVideoId] = useState('sample/multi_vehicle_indian_street_gt.mp4')
  const [videoTracker, setVideoTracker] = useState(state?.settings?.tracker_type || 'bytetrack')
  const [videoStride, setVideoStride] = useState(2)
  const [camActive, setCamActive] = useState(false)
  const [camError, setCamError] = useState('')
  const [dragOver, setDragOver] = useState(false)
  const [statsScope, setStatsScope] = useState('current_frame')
  const [inspectedPlate, setInspectedPlate] = useState(null)
  const [hitlCorrection, setHitlCorrection] = useState('')
  const [hitlNotes, setHitlNotes] = useState('')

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
    <div className="flex-1 min-h-0 flex flex-col lg:flex-row overflow-y-auto lg:overflow-hidden bg-[#080D17]">
      {/* Hidden webcam capture elements */}
      <video ref={videoElemRef} className="hidden" playsInline muted />
      <canvas ref={canvasRef} className="hidden" />

      {/* CENTER PANEL: Main Video Canvas + Compact Source Action Bar + Bottom 3-Card Strip */}
      <div className="flex-1 flex flex-col min-w-0 p-3.5 gap-3 min-h-[540px] lg:min-h-0">
        {/* Main Annotated Video / Image Stage (supports direct drag-and-drop upload) */}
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
          className={`relative flex-1 min-h-[300px] bg-[#05080F] rounded-lg overflow-hidden flex items-center justify-center transition-colors ${
            dragOver ? 'border-2 border-dashed border-blue-400' : 'border border-[#192438]'
          }`}
        >
          {state?.annotated_frame_b64 ? (
            <img
              src={state.annotated_frame_b64}
              alt={state.source_label || 'Annotated Surveillance Feed'}
              className="w-full h-full object-contain select-none"
            />
          ) : (
            <div className="text-center text-slate-400 p-6">
              <Loader2 className="w-8 h-8 animate-spin mx-auto mb-2 text-blue-500" />
              <p className="text-xs">Running AI detection model on initial scene...</p>
            </div>
          )}

          {(busy || isProcessingVideo) && (
            <div className="absolute bottom-3 left-3 bg-[#090F1B]/85 backdrop-blur-sm border border-blue-500/40 rounded-md px-3 py-1.5 flex items-center gap-2 text-xs text-blue-200 pointer-events-none">
              <Loader2 className="w-3.5 h-3.5 animate-spin text-blue-400" />
              <span>
                {busy
                  ? 'Uploading & running AI pipeline...'
                  : `Processing frame ${state.frame_idx + 1}/${state.total_frames || '?'} (annotated video streaming)...`}
              </span>
            </div>
          )}

          {/* Top-Left Camera / Source Name & Timestamp Overlay (exact VisionGuard placement) */}
          <div className="absolute top-3 left-3 bg-[#090F1B]/80 backdrop-blur-[2px] border border-white/10 rounded-md px-3 py-1.5 pointer-events-none">
            <div className="flex items-center gap-2">
              <span
                className={`w-2 h-2 rounded-full ${
                  isProcessingVideo ? 'bg-amber-400 animate-pulse' : 'bg-red-500'
                }`}
              />
              <span className="text-[13px] font-semibold text-white tracking-tight">
                {state?.source_label || 'Cam 01 - Image Input'}
              </span>
            </div>
            <div className="text-[11px] font-mono text-slate-300 mt-0.5 flex items-center gap-2">
              <span>{state?.timestamp || '--'}</span>
              {state?.image_width > 0 && (
                <span className="text-slate-400">
                  • {state.image_width}×{state.image_height}
                </span>
              )}
            </div>
          </div>

          {/* Top-Right LIVE / PROCESSING Status Pill */}
          <div className="absolute top-3 right-3 bg-[#090F1B]/85 backdrop-blur-[2px] border border-slate-700/70 rounded-full px-3 py-1 flex items-center gap-2 text-[11px] font-semibold tracking-wider pointer-events-none">
            <span
              className={`w-2 h-2 rounded-full ${
                isProcessingVideo
                  ? 'bg-amber-400 animate-ping'
                  : camActive
                    ? 'bg-emerald-400 animate-pulse'
                    : 'bg-emerald-400'
              }`}
            />
            <span className={isProcessingVideo ? 'text-amber-300' : 'text-emerald-300'}>
              {isProcessingVideo
                ? `PROCESSING ${state.frame_idx + 1}/${state.total_frames || '?'}`
                : 'LIVE'}
            </span>
            {state?.fps > 0 && (
              <span className="text-slate-300 font-mono pl-1 border-l border-slate-700">
                {state.fps.toFixed(1)} FPS
              </span>
            )}
          </div>
        </div>

        {/* Slim Always-Accessible Pipeline Control Strip (native <label> file pickers + mode actions) */}
        <div className="bg-[#0D1525] border border-[#192438] rounded-lg px-3 py-2 flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex flex-wrap items-center gap-2">
            {/* Native label-wrapped file pickers so photo & video upload ALWAYS opens cleanly across browsers */}
            <label
              className={`inline-flex items-center gap-1.5 text-white text-xs font-medium px-3 py-1.5 rounded-md cursor-pointer transition-colors ${
                activeMode === 'image' ? 'bg-[#1D6CF2] hover:bg-blue-500' : 'bg-[#162238] hover:bg-[#1E2E4A] border border-[#273857]'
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
                accept="image/*,.jpg,.jpeg,.png,.webp,.bmp,.jfif"
                className="sr-only"
                onChange={(e) => {
                  const f = e.target.files?.[0]
                  if (f) handleAnyFilePicked(f)
                  e.target.value = ''
                }}
              />
            </label>

            <label
              className={`inline-flex items-center gap-1.5 text-white text-xs font-medium px-3 py-1.5 rounded-md cursor-pointer transition-colors ${
                activeMode === 'video' ? 'bg-[#1D6CF2] hover:bg-blue-500' : 'bg-[#162238] hover:bg-[#1E2E4A] border border-[#273857]'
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
                  className="bg-[#111B2E] border border-[#22324D] text-xs text-slate-200 rounded-md px-2 py-1.5 max-w-[190px]"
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
                  className="inline-flex items-center gap-1 bg-[#162238] hover:bg-[#1E2E4A] border border-[#273857] text-slate-200 text-xs font-medium px-2.5 py-1.5 rounded-md transition-colors"
                >
                  <Play className="w-3.5 h-3.5 text-emerald-400" />
                  Run Sample
                </button>
              </>
            )}

            {activeMode === 'video' && (
              <>
                <select
                  value={selectedVideoId}
                  onChange={(e) => setSelectedVideoId(e.target.value)}
                  className="bg-[#111B2E] border border-[#22324D] text-xs text-slate-200 rounded-md px-2 py-1.5 max-w-[170px]"
                >
                  {(samples?.videos || [{ id: 'sample/multi_vehicle_indian_street_gt.mp4', name: 'multi_vehicle_indian_street_gt.mp4' }]).map((v) => (
                    <option key={v.id} value={v.id}>
                      {v.name}
                    </option>
                  ))}
                </select>
                <select
                  value={videoTracker}
                  onChange={(e) => setVideoTracker(e.target.value)}
                  className="bg-[#111B2E] border border-[#22324D] text-xs text-slate-200 rounded-md px-2 py-1.5"
                >
                  <option value="bytetrack">ByteTrack</option>
                  <option value="botsort">BoT-SORT</option>
                </select>
                <select
                  value={videoStride}
                  onChange={(e) => setVideoStride(Number(e.target.value))}
                  title="Frame stride (higher = faster streaming)"
                  className="bg-[#111B2E] border border-[#22324D] text-xs text-slate-200 rounded-md px-2 py-1.5"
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
                    className="inline-flex items-center gap-1 bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium px-2.5 py-1.5 rounded-md transition-colors"
                  >
                    <Play className="w-3.5 h-3.5" />
                    Stream
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={onStopStream}
                    className="inline-flex items-center gap-1 bg-red-600 hover:bg-red-500 text-white text-xs font-medium px-2.5 py-1.5 rounded-md transition-colors"
                  >
                    <Square className="w-3.5 h-3.5" />
                    Stop
                  </button>
                )}
                {state?.output_video_url && (
                  <a
                    href={apiUrl(state.output_video_url)}
                    download
                    className="inline-flex items-center gap-1 bg-[#162238] hover:bg-[#1E2E4A] border border-blue-500/40 text-blue-300 text-xs font-medium px-2.5 py-1.5 rounded-md transition-colors"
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
                    className="inline-flex items-center gap-1.5 bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-medium px-3 py-1.5 rounded-md transition-colors"
                  >
                    <Camera className="w-3.5 h-3.5" />
                    Start Camera
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={stopCameraStream}
                    className="inline-flex items-center gap-1.5 bg-red-600 hover:bg-red-500 text-white text-xs font-medium px-3 py-1.5 rounded-md transition-colors"
                  >
                    <Square className="w-3.5 h-3.5" />
                    Stop Camera
                  </button>
                )}
                <button
                  type="button"
                  onClick={onResetCamera}
                  className="inline-flex items-center gap-1 bg-[#162238] hover:bg-[#1E2E4A] border border-[#273857] text-slate-200 text-xs font-medium px-2.5 py-1.5 rounded-md transition-colors"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  Reset IDs
                </button>
              </>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            {/* Compact Accuracy / Balanced / Real-Time Pipeline Selector */}
            <div className="inline-flex bg-[#0A111E] border border-[#22324D] rounded-md p-0.5 text-[11px]">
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
                    className={`px-2 py-1 rounded transition-colors ${
                      active ? 'bg-[#1D6CF2] text-white font-semibold' : 'text-slate-400 hover:text-white'
                    }`}
                  >
                    {m.label}
                  </button>
                )
              })}
            </div>

            <span className="text-[11px] text-slate-400 font-mono">
              {camError ? (
                <span className="text-amber-400">{camError}</span>
              ) : state?.stage_timings_ms ? (
                `Obj ${state.stage_timings_ms.obj_det_ms}ms • Plate ${state.stage_timings_ms.plate_det_ms}ms • OCR ${state.stage_timings_ms.ocr_ms}ms`
              ) : (
                `Latency: ${state?.latency_ms ?? 0}ms`
              )}
            </span>
          </div>
        </div>

        {/* BOTTOM SOURCE PREVIEW STRIP (Strictly 3 real inputs matching VisionGuard card framing) */}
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
                className={`group relative rounded-lg overflow-hidden text-left flex flex-col justify-between bg-[#0C1424] transition-all h-[96px] sm:h-full ${
                  isSelected
                    ? 'border-2 border-[#2563EB] shadow-[0_0_0_1px_rgba(37,99,235,0.35)]'
                    : 'border border-[#1A263C] hover:border-slate-600'
                }`}
              >
                <div className="relative flex-1 min-h-0 w-full bg-[#060A12] overflow-hidden flex items-center justify-center">
                  {previewUrl ? (
                    <img
                      src={previewUrl}
                      alt={card.title}
                      className="w-full h-full object-cover opacity-85 group-hover:opacity-100 transition-opacity"
                    />
                  ) : (
                    <div className="flex flex-col items-center justify-center text-slate-500">
                      <Icon className="w-5 h-5 mb-1 text-slate-400" />
                      <span className="text-[10px]">{card.sub}</span>
                    </div>
                  )}
                </div>

                <div className="w-full bg-[#0B1220]/95 px-2.5 py-1.5 flex items-center justify-between border-t border-[#182439]">
                  <span className="flex items-center gap-1.5 text-[11px] font-medium text-slate-200 truncate">
                    <span
                      className={`w-2 h-2 rounded-full shrink-0 ${
                        isLiveCard ? 'bg-emerald-400' : isSelected ? 'bg-blue-400' : 'bg-slate-500'
                      }`}
                    />
                    {card.title}
                  </span>
                  <span className="text-[10px] text-slate-500 truncate ml-2">{card.key === state?.source_mode ? 'ACTIVE' : 'READY'}</span>
                </div>
              </button>
            )
          })}
        </div>
      </div>

      {/* RIGHT PANEL: 8 Compact Stats + Recent Detections + Number Plate Recognition */}
      <aside className="w-full lg:w-[356px] xl:w-[382px] shrink-0 bg-[#0A111E] border-t lg:border-t-0 lg:border-l border-[#182439] flex flex-col overflow-y-auto p-3.5 gap-3">
        {/* Top-Right Scope Toggle & 2x4 Statistics Grid */}
        <div className="flex flex-col gap-2 shrink-0">
          <div className="flex items-center justify-between">
            <h2 className="text-[12.5px] font-semibold text-slate-300 uppercase tracking-wider">Live Statistics</h2>
            <div className="inline-flex bg-[#10192A] border border-[#1B2A42] rounded p-0.5 text-[10px]">
              <button
                type="button"
                onClick={() => setStatsScope('current_frame')}
                className={`px-2 py-0.5 rounded ${statsScope === 'current_frame' ? 'bg-[#1D6CF2] text-white font-semibold' : 'text-slate-400'}`}
              >
                Current Frame
              </button>
              <button
                type="button"
                onClick={() => setStatsScope('cumulative_unique')}
                className={`px-2 py-0.5 rounded ${statsScope === 'cumulative_unique' ? 'bg-[#1D6CF2] text-white font-semibold' : 'text-slate-400'}`}
              >
                Unique Tracked
              </button>
            </div>
          </div>

          {(() => {
            const scoped = state?.stats_breakdown?.[statsScope] || stats
            return (
              <div className="grid grid-cols-2 gap-2">
                <StatCard icon={User} label="People" value={scoped.people ?? 0} iconBg="bg-blue-500/15" iconColor="text-blue-400" />
                <StatCard icon={Car} label="Vehicles" value={scoped.vehicles ?? 0} iconBg="bg-sky-500/15" iconColor="text-sky-400" />
                <StatCard icon={Car} label="Cars" value={scoped.cars ?? 0} iconBg="bg-indigo-500/15" iconColor="text-indigo-400" />
                <StatCard icon={Bike} label="Motorcycles" value={scoped.motorcycles ?? 0} iconBg="bg-yellow-500/15" iconColor="text-yellow-400" />
                <StatCard icon={Bus} label="Buses" value={scoped.buses ?? 0} iconBg="bg-red-500/15" iconColor="text-red-400" />
                <StatCard icon={Truck} label="Trucks" value={scoped.trucks ?? 0} iconBg="bg-purple-500/15" iconColor="text-purple-400" />
                <StatCard icon={Bike} label="Bicycles" value={scoped.bicycles ?? 0} iconBg="bg-amber-500/15" iconColor="text-amber-400" />
                <StatCard icon={ScanText} label="Number Plates" value={scoped.number_plates ?? 0} iconBg="bg-emerald-500/15" iconColor="text-emerald-400" />
              </div>
            )
          })()}
        </div>

        {/* Middle-Right Recent Detections List */}
        <div className="flex flex-col gap-2 shrink-0">
          <div className="flex items-center justify-between">
            <h2 className="text-[13.5px] font-semibold text-white">Recent Detections</h2>
            <button
              type="button"
              onClick={() => onNavigateTab('vehicles')}
              className="text-[11px] font-medium text-blue-400 hover:text-blue-300 transition-colors"
            >
              View All →
            </button>
          </div>

          <div className="space-y-2 max-h-[210px] overflow-y-auto pr-0.5">
            {detections.length === 0 ? (
              <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3 text-xs text-slate-400 text-center">
                No detections in current frame yet.
              </div>
            ) : (
              detections.slice(0, 8).map((det) => {
                const badgeCls =
                  BADGE_CLASSES_BY_CLASS[det.class_id] ||
                  'bg-slate-600/25 text-slate-200 border-slate-500/40'
                return (
                  <div
                    key={det.id}
                    className="group bg-[#10192A] border border-[#1B2A42] hover:border-slate-600/80 rounded-lg p-2 flex items-center gap-2.5 transition-colors"
                  >
                    {det.thumbnail_b64 ? (
                      <img
                        src={det.thumbnail_b64}
                        alt={det.class_name}
                        className="w-10 h-10 rounded object-cover border border-slate-700/70 shrink-0 bg-black"
                      />
                    ) : (
                      <div className="w-10 h-10 rounded bg-[#162238] flex items-center justify-center shrink-0 text-slate-500">
                        <Car className="w-4 h-4" />
                      </div>
                    )}

                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-1.5">
                        <span className="text-[12.5px] font-semibold text-white truncate">
                          {det.class_name}
                        </span>
                        {det.track_id !== null && det.track_id !== undefined && (
                          <span className="text-[10px] font-mono bg-blue-500/15 text-blue-300 border border-blue-500/30 px-1.5 py-0.2 rounded">
                            ID:{det.track_id}
                          </span>
                        )}
                      </div>
                      <div className="text-[10.5px] text-slate-400 truncate">{det.source_name}</div>
                      <div className="text-[10px] font-mono text-slate-500">{det.time_only}</div>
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
                      className="opacity-0 group-hover:opacity-100 p-1 rounded hover:bg-[#1E2E4A] text-slate-400 hover:text-amber-300 transition-opacity"
                    >
                      <Flag className="w-3.5 h-3.5" />
                    </button>

                    <span
                      className={`px-2 py-0.5 rounded text-[11px] font-semibold border tabular-nums shrink-0 ${badgeCls}`}
                    >
                      {Number(det.confidence).toFixed(2)}
                    </span>
                  </div>
                )
              })
            )}
          </div>
        </div>

        {/* Lower-Right Dedicated Number Plate Recognition Panel */}
        <div className="flex flex-col gap-2 pt-2 border-t border-[#182439] flex-1 min-h-[175px]">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-[13.5px] font-semibold text-white flex items-center gap-1.5 truncate">
              <CreditCard className="w-4 h-4 text-blue-400 shrink-0" />
              <span className="truncate">Number Plate Recognition</span>
            </h2>
            <div className="flex items-center gap-2 shrink-0">
              <a
                href={apiUrl('/api/export/csv')}
                download="visionguard_detections.csv"
                className="text-[10.5px] font-medium text-emerald-400 hover:text-emerald-300 border border-emerald-500/30 bg-emerald-500/10 rounded px-1.5 py-0.5 inline-flex items-center gap-1"
              >
                <Download className="w-3 h-3" />
                CSV
              </a>
              <button
                type="button"
                onClick={() => onNavigateTab('plates')}
                className="text-[11px] font-medium text-blue-400 hover:text-blue-300 transition-colors"
              >
                View All →
              </button>
            </div>
          </div>

          <div className="space-y-2 overflow-y-auto pr-0.5 flex-1">
            {plates.length === 0 ? (
              <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3 text-xs text-slate-400 text-center">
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
                    className="w-full text-left bg-[#10192A] border border-[#1B2A42] hover:border-blue-500/50 rounded-lg p-2 flex items-center gap-2.5 transition-colors"
                  >
                    {p.thumbnail_b64 ? (
                      <img
                        src={p.thumbnail_b64}
                        alt={p.plate_text || recStatus}
                        className="w-[74px] h-10 rounded object-contain bg-black border border-slate-700/80 shrink-0"
                      />
                    ) : (
                      <div className="w-[74px] h-10 rounded bg-[#162238] flex items-center justify-center text-[10px] text-slate-500 shrink-0">
                        NO CROP
                      </div>
                    )}

                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        {p.plate_text ? (
                          <span className="text-[13px] font-mono font-bold tracking-wider text-white">
                            {p.plate_text}
                          </span>
                        ) : (
                          <span className="text-[11px] font-semibold text-amber-300">
                            {p.raw_text ? `[${p.raw_text}]` : 'Unreadable Plate'}
                          </span>
                        )}
                        <span
                          className={`text-[9.5px] font-semibold px-1.5 py-0.2 rounded border ${
                            recStatus === 'Confirmed'
                              ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/35'
                              : recStatus === 'Uncertain'
                                ? 'bg-amber-500/15 text-amber-300 border-amber-500/35'
                                : 'bg-slate-600/30 text-slate-300 border-slate-500/40'
                          }`}
                        >
                          {recStatus}
                        </span>
                      </div>
                      <div className="text-[10.5px] text-slate-400 truncate mt-0.5">
                        {p.vehicle_track_id !== null && p.vehicle_track_id !== undefined
                          ? `Track #${p.vehicle_track_id} (${p.vehicle_class})`
                          : `Detected (${p.vehicle_class})`}
                      </div>
                      <div className="text-[10px] font-mono text-slate-500">{p.time_only} • Click to inspect</div>
                    </div>

                    <span
                      className={`px-2 py-0.5 rounded text-[11px] font-semibold border tabular-nums shrink-0 ${
                        recStatus === 'Confirmed'
                          ? 'bg-emerald-500/20 text-emerald-300 border-emerald-500/40'
                          : recStatus === 'Uncertain'
                            ? 'bg-amber-500/20 text-amber-300 border-amber-500/40'
                            : 'bg-slate-700/40 text-slate-300 border-slate-600/50'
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
        <div className="fixed inset-0 z-50 bg-black/75 flex items-center justify-center p-4" onClick={() => setInspectedPlate(null)}>
          <div
            className="w-full max-w-md bg-[#0E1729] border border-[#243656] rounded-xl p-4 space-y-3 shadow-2xl"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-[#1C2C47] pb-2">
              <div className="flex items-center gap-2">
                <CreditCard className="w-4 h-4 text-blue-400" />
                <h3 className="text-sm font-bold text-white">Plate Crop Inspector &amp; HITL Flagging</h3>
              </div>
              <button type="button" onClick={() => setInspectedPlate(null)} className="text-slate-400 hover:text-white">
                <X className="w-4 h-4" />
              </button>
            </div>

            {inspectedPlate.thumbnail_b64 && (
              <div className="bg-black rounded-lg border border-slate-700 p-2 flex items-center justify-center">
                <img
                  src={inspectedPlate.thumbnail_b64}
                  alt="Inspected plate"
                  className="max-h-40 object-contain"
                />
              </div>
            )}

            <div className="grid grid-cols-2 gap-2 text-xs">
              <div className="bg-[#131F36] rounded p-2">
                <div className="text-[10px] text-slate-400">Recognized Text</div>
                <div className="font-mono font-bold text-white mt-0.5">{inspectedPlate.plate_text || '--'}</div>
              </div>
              <div className="bg-[#131F36] rounded p-2">
                <div className="text-[10px] text-slate-400">Status &amp; OCR Conf</div>
                <div className="font-semibold text-white mt-0.5">
                  {inspectedPlate.recognition_status || inspectedPlate.status} • {(inspectedPlate.ocr_confidence * 100).toFixed(1)}%
                </div>
              </div>
              <div className="bg-[#131F36] rounded p-2">
                <div className="text-[10px] text-slate-400">Raw Engine Output</div>
                <div className="font-mono text-slate-200 mt-0.5 truncate">{inspectedPlate.raw_text || '--'}</div>
              </div>
              <div className="bg-[#131F36] rounded p-2">
                <div className="text-[10px] text-slate-400">Blur Variance / Det Conf</div>
                <div className="font-mono text-slate-200 mt-0.5">
                  {inspectedPlate.blur_score ?? '--'} • {(inspectedPlate.det_confidence * 100).toFixed(1)}%
                </div>
              </div>
            </div>

            <div className="border-t border-[#1C2C47] pt-2.5 space-y-2">
              <div className="text-[11px] font-semibold text-slate-300">
                Queue Correction into Controlled HITL Review (Settings tab)
              </div>
              <input
                type="text"
                value={hitlCorrection}
                onChange={(e) => setHitlCorrection(e.target.value)}
                placeholder="Corrected plate string (e.g. KA01AB1234)"
                className="w-full bg-[#09101D] border border-[#22324D] rounded px-2.5 py-1.5 text-xs font-mono text-white"
              />
              <input
                type="text"
                value={hitlNotes}
                onChange={(e) => setHitlNotes(e.target.value)}
                placeholder="Optional note (e.g. blur, glare, partial box)"
                className="w-full bg-[#09101D] border border-[#22324D] rounded px-2.5 py-1.5 text-xs text-white"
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
                className="w-full bg-amber-600 hover:bg-amber-500 text-white text-xs font-semibold py-2 rounded-md inline-flex items-center justify-center gap-1.5"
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
