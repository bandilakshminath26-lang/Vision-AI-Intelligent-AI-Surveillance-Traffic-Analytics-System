import React, { useCallback, useEffect, useRef, useState } from 'react'
import { apiUrl, getWsUrl, setApiBaseUrl } from './config'
import TopHeader from './components/TopHeader'
import Sidebar from './components/Sidebar'
import LiveView from './components/LiveView'
import {
  AlertsView,
  AnalyticsView,
  CamerasView,
  RecordingsView,
  ReportsView,
  SearchGalleryView,
  SettingsView,
} from './components/SecondaryViews'

export default function App() {
  const [activeTab, setActiveTab] = useState('live')
  const [activeMode, setActiveMode] = useState('image')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [state, setState] = useState(null)
  const [samples, setSamples] = useState({ images: [], videos: [] })
  const [benchmarks, setBenchmarks] = useState(null)
  const [recordings, setRecordings] = useState([])
  const [reports, setReports] = useState([])
  const [hitlData, setHitlData] = useState({ pending: [], verified: [], promotion_gate: {} })
  const [busy, setBusy] = useState(false)
  const [wsConnected, setWsConnected] = useState(false)

  const wsRef = useRef(null)
  const wsReconnectTimerRef = useRef(null)
  const camInFlightRef = useRef(false)
  const camSafetyTimerRef = useRef(null)
  const pendingStreamCmdRef = useRef(null)
  const [errorBanner, setErrorBanner] = useState('')
  const [toastMsg, setToastMsg] = useState('')

  const showToast = (msg) => {
    setToastMsg(msg)
    setTimeout(() => setToastMsg(''), 3500)
  }

  const refreshLists = useCallback(async () => {
    try {
      const [sampRes, recRes, repRes, benchRes, hitlRes] = await Promise.all([
        fetch(apiUrl('/api/samples')).then((r) => r.json()),
        fetch(apiUrl('/api/recordings')).then((r) => r.json()),
        fetch(apiUrl('/api/reports')).then((r) => r.json()),
        fetch(apiUrl('/api/benchmarks')).then((r) => r.json()),
        fetch(apiUrl('/api/hitl/samples')).then((r) => r.json()),
      ])
      setSamples(sampRes)
      setRecordings(recRes.recordings || [])
      setReports(repRes.reports || [])
      setBenchmarks(benchRes)
      setHitlData(hitlRes)
    } catch {
      // Backend still starting; retried on reconnect
    }
  }, [])

  useEffect(() => {
    let alive = true
    fetch(apiUrl('/api/state'))
      .then((r) => r.json())
      .then((data) => {
        if (alive) {
          setState(data)
          if (data.source_mode) setActiveMode(data.source_mode)
        }
      })
      .catch(() => {})
    refreshLists()

    const connectWs = () => {
      const ws = new WebSocket(getWsUrl())
      wsRef.current = ws
      ws.onopen = () => {
        setWsConnected(true)
        if (pendingStreamCmdRef.current) {
          ws.send(JSON.stringify(pendingStreamCmdRef.current))
          pendingStreamCmdRef.current = null
        }
      }
      ws.onclose = () => {
        setWsConnected(false)
        if (alive) {
          if (wsReconnectTimerRef.current) clearTimeout(wsReconnectTimerRef.current)
          wsReconnectTimerRef.current = setTimeout(connectWs, 1500)
        }
      }
      ws.onmessage = (evt) => {
        let msg = null
        try {
          msg = JSON.parse(evt.data)
        } catch {
          return
        }
        if ((msg.type === 'preview' || msg.type === 'frame' || msg.type === 'completed') && msg.state) {
          if (msg.type !== 'preview') {
            camInFlightRef.current = false
            if (camSafetyTimerRef.current) {
              clearTimeout(camSafetyTimerRef.current)
              camSafetyTimerRef.current = null
            }
          }
          setState(msg.state)
          if (msg.type === 'completed') {
            refreshLists()
          }
        } else if (msg.type === 'error') {
          camInFlightRef.current = false
          if (camSafetyTimerRef.current) {
            clearTimeout(camSafetyTimerRef.current)
            camSafetyTimerRef.current = null
          }
          setErrorBanner(msg.detail || 'Stream processing error')
        }
      }
    }
    connectWs()

    return () => {
      alive = false
      if (wsReconnectTimerRef.current) clearTimeout(wsReconnectTimerRef.current)
      if (camSafetyTimerRef.current) clearTimeout(camSafetyTimerRef.current)
      if (wsRef.current) {
        wsRef.current.onclose = null
        wsRef.current.close()
      }
    }
  }, [refreshLists])

  const handleUploadImage = async (file) => {
    setActiveMode('image')
    setBusy(true)
    setErrorBanner('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      const res = await fetch(apiUrl('/api/infer/image'), { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Image upload failed')
      if (data?.state) setState(data.state)
    } catch (err) {
      setErrorBanner(err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleSelectSampleImage = async (sampleName) => {
    setActiveMode('image')
    setBusy(true)
    setErrorBanner('')
    try {
      const fd = new FormData()
      fd.append('sample_name', sampleName)
      const res = await fetch(apiUrl('/api/infer/image'), { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Sample image failed')
      if (data?.state) setState(data.state)
    } catch (err) {
      setErrorBanner(err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleUploadVideo = async (file) => {
    setActiveMode('video')
    setBusy(true)
    setErrorBanner('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      const res = await fetch(apiUrl('/api/upload/video'), { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Video upload failed')
      if (data?.state) setState(data.state)
      await refreshLists()
      return data
    } catch (err) {
      setErrorBanner(err.message)
      return null
    } finally {
      setBusy(false)
    }
  }

  const handleStartVideoStream = (videoId, tracker, stride, maxFrames) => {
    const cmd = {
      action: 'stream_video',
      video_id: videoId,
      tracker,
      stride,
      max_frames: maxFrames,
    }
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify(cmd))
    } else {
      pendingStreamCmdRef.current = cmd
    }
  }

  const handleStopStream = () => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'stop' }))
    }
  }

  const handleSendCameraFrame = (imageB64, frameIdx, track) => {
    if (wsRef.current?.readyState === WebSocket.OPEN && !camInFlightRef.current) {
      camInFlightRef.current = true
      if (camSafetyTimerRef.current) clearTimeout(camSafetyTimerRef.current)
      camSafetyTimerRef.current = setTimeout(() => {
        camInFlightRef.current = false
        camSafetyTimerRef.current = null
      }, 6000)
      wsRef.current.send(
        JSON.stringify({
          action: 'camera_frame',
          image_b64: imageB64,
          frame_idx: frameIdx,
          track,
        })
      )
    }
  }

  const handleResetCamera = () => {
    if (wsRef.current?.readyState === WebSocket.OPEN) {
      wsRef.current.send(JSON.stringify({ action: 'reset_camera' }))
    }
  }

  const handleSaveSettings = async (payload, backendUrlOverride) => {
    if (backendUrlOverride !== undefined) setApiBaseUrl(backendUrlOverride)
    const res = await fetch(apiUrl('/api/settings'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
    const data = await res.json()
    if (!res.ok) {
      throw new Error(data?.detail || 'Failed to apply settings')
    }
    if (data?.ok) {
      const st = await fetch(apiUrl('/api/state')).then((r) => r.json())
      setState(st)
      await refreshLists()
    }
  }

  const handleSwitchProcessingMode = async (newMode) => {
    setBusy(true)
    setErrorBanner('')
    try {
      const cur = state?.settings || {
        processing_mode: 'balanced',
        object_model: 'auto',
        accel_backend: 'INTEL_GPU',
        tracker_type: 'bytetrack',
        obj_conf: 0.25,
        plate_conf: 0.25,
        ocr_min_conf: 0.45,
        ocr_interval: 6,
      }
      await handleSaveSettings({ ...cur, processing_mode: newMode, object_model: cur.object_model || 'auto' })
      showToast(`Switched pipeline to ${newMode.toUpperCase()} mode`)
    } catch (err) {
      setErrorBanner(err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleSelectObjectModel = async (newModelKey) => {
    setBusy(true)
    setErrorBanner('')
    try {
      const cur = state?.settings || {
        processing_mode: 'balanced',
        object_model: 'auto',
        accel_backend: 'INTEL_GPU',
        tracker_type: 'bytetrack',
        obj_conf: 0.25,
        plate_conf: 0.25,
        ocr_min_conf: 0.45,
        ocr_interval: 6,
      }
      const labelMap = {
        auto: 'YOLO26n (Existing)',
        uvh26: 'UVH-26 YOLOv11-S',
        uvh26_dual: 'Dual Detector (UVH-26 + YOLO26n)',
      }
      await handleSaveSettings({ ...cur, object_model: newModelKey })
      showToast(`Switched detector to ${labelMap[newModelKey] || newModelKey}`)
    } catch (err) {
      setErrorBanner(err.message)
    } finally {
      setBusy(false)
    }
  }

  const handleFlagHitl = async (payload) => {
    try {
      const res = await fetch(apiUrl('/api/hitl/flag'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'HITL flag failed')
      await refreshLists()
      showToast('Sample queued in HITL review list (no auto-retrain).')
      return true
    } catch (err) {
      setErrorBanner(err.message)
      return false
    }
  }

  const handleVerifyHitl = async (payload) => {
    try {
      const res = await fetch(apiUrl('/api/hitl/verify'), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'HITL verify failed')
      await refreshLists()
      showToast(
        payload.action === 'approve'
          ? `Approved sample into datasets/hitl_curated/v1 (${data.verified_count} total).`
          : 'Rejected sample from pending queue.'
      )
    } catch (err) {
      setErrorBanner(err.message)
    }
  }

  const alerts = state?.alerts || []

  return (
    <div className="h-screen w-screen flex flex-col bg-[#000000] text-[#FFFFFF] overflow-hidden">
      <TopHeader
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        onSearchSubmit={() => {
          if (searchQuery.trim()) setActiveTab('plates')
        }}
        alertCount={alerts.length}
        onOpenAlerts={() => setActiveTab('alerts')}
        onToggleSidebar={() => setMobileOpen((v) => !v)}
      />

      {errorBanner && (
        <div className="bg-[#150A0A] border-b border-[#EF4444]/50 px-4 py-1.5 text-xs text-red-200 flex items-center justify-between">
          <span>{errorBanner}</span>
          <button type="button" onClick={() => setErrorBanner('')} className="text-[#EF4444] hover:text-white font-semibold">
            Dismiss
          </button>
        </div>
      )}
      {toastMsg && !errorBanner && (
        <div className="bg-[#101010] border-b border-[#00D68F]/40 px-4 py-1 text-xs text-[#00D68F] flex items-center justify-between">
          <span>{toastMsg}</span>
          <button type="button" onClick={() => setToastMsg('')} className="text-[#00D68F] hover:text-white font-semibold">
            OK
          </button>
        </div>
      )}

      <div className="flex-1 min-h-0 flex relative">
        <Sidebar
          activeTab={activeTab}
          onSelectTab={setActiveTab}
          alertCount={alerts.length}
          mobileOpen={mobileOpen}
          onCloseMobile={() => setMobileOpen(false)}
        />

        {activeTab === 'live' && (
          <LiveView
            state={state}
            samples={samples}
            busy={busy}
            activeMode={activeMode}
            setActiveMode={setActiveMode}
            onUploadImage={handleUploadImage}
            onSelectSampleImage={handleSelectSampleImage}
            onUploadVideo={handleUploadVideo}
            onStartVideoStream={handleStartVideoStream}
            onStopStream={handleStopStream}
            wsConnected={wsConnected}
            onSendCameraFrame={handleSendCameraFrame}
            onResetCamera={handleResetCamera}
            onSwitchProcessingMode={handleSwitchProcessingMode}
            onSelectObjectModel={handleSelectObjectModel}
            onFlagHitl={handleFlagHitl}
            onNavigateTab={setActiveTab}
          />
        )}

        {activeTab === 'cameras' && (
          <CamerasView
            state={state}
            onJumpLive={(mode) => {
              setActiveMode(mode)
              setActiveTab('live')
            }}
          />
        )}

        {activeTab === 'analytics' && <AnalyticsView state={state} benchmarks={benchmarks} />}

        {activeTab === 'alerts' && <AlertsView alerts={alerts} />}

        {activeTab === 'recordings' && <RecordingsView recordings={recordings} />}

        {(activeTab === 'people' || activeTab === 'vehicles' || activeTab === 'plates') && (
          <SearchGalleryView
            mode={activeTab}
            detections={state?.recent_detections || []}
            plates={state?.plate_records || []}
            ocrTelemetry={state?.ocr_telemetry}
            query={searchQuery}
            onQueryChange={setSearchQuery}
          />
        )}

        {activeTab === 'reports' && <ReportsView reports={reports} benchmarks={benchmarks} />}

        {activeTab === 'settings' && (
          <SettingsView
            settings={state?.settings}
            hardware={state?.hardware}
            liveMetrics={{
              latencyMs: state?.latency_ms,
              objDetMs: state?.stage_timings_ms?.obj_det_ms,
              fps: state?.fps,
            }}
            onSaveSettings={handleSaveSettings}
            hitlData={hitlData}
            onVerifyHitl={handleVerifyHitl}
          />
        )}
      </div>
    </div>
  )
}
