import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  DEFAULT_LOCAL_BACKEND_URL,
  apiFetch,
  apiUrl,
  getDisplayApiBaseUrl,
  getWsUrl,
  isRemoteHostedOrigin,
  queryLocalNetworkPermission,
  setApiBaseUrl,
  testBackendConnection,
} from './config'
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
  const [backendStatus, setBackendStatus] = useState('checking')
  const [backendError, setBackendError] = useState('')
  const [lnaPermission, setLnaPermission] = useState('unknown')
  const [backendLatencyMs, setBackendLatencyMs] = useState(null)
  const [lastCheckedAt, setLastCheckedAt] = useState(null)
  const [showLocalGuide, setShowLocalGuide] = useState(false)
  const [backendReconnectSeq, setBackendReconnectSeq] = useState(0)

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

  const formatNetworkError = useCallback((err) => {
    const raw = String(err?.message || err || 'Request failed')
    if (/failed to fetch|networkerror|load failed/i.test(raw)) {
      return `Local AI backend unreachable at ${getDisplayApiBaseUrl()}. Start backend/server.py locally and allow Chrome Local Network Access.`
    }
    return raw
  }, [])

  const refreshLists = useCallback(async () => {
    try {
      const fetchJson = async (url) => {
        const res = await apiFetch(url)
        const ctype = (res.headers.get('content-type') || '').toLowerCase()
        if (!res.ok || !ctype.includes('application/json')) {
          throw new Error(`Invalid backend JSON response from ${url}`)
        }
        return res.json()
      }
      const [sampRes, recRes, repRes, benchRes, hitlRes] = await Promise.all([
        fetchJson(apiUrl('/api/samples')),
        fetchJson(apiUrl('/api/recordings')),
        fetchJson(apiUrl('/api/reports')),
        fetchJson(apiUrl('/api/benchmarks')),
        fetchJson(apiUrl('/api/hitl/samples')),
      ])
      setSamples(sampRes)
      setRecordings(recRes.recordings || [])
      setReports(repRes.reports || [])
      setBenchmarks(benchRes)
      setHitlData(hitlRes)
    } catch {
      // Backend offline or starting; handled cleanly by connection status banner
    }
  }, [])

  const applyProbeOutcome = useCallback(
    async (probe) => {
      setLastCheckedAt(new Date().toLocaleTimeString())
      setBackendLatencyMs(probe.latencyMs ?? null)
      if (probe.permissionState) setLnaPermission(probe.permissionState)

      if (probe.ok) {
        setBackendStatus('connected')
        setBackendError('')
        setErrorBanner('')
        try {
          const stRes = await apiFetch(apiUrl('/api/state'))
          const ctype = (stRes.headers.get('content-type') || '').toLowerCase()
          if (stRes.ok && ctype.includes('application/json')) {
            const st = await stRes.json()
            setState(st)
            if (st.source_mode) setActiveMode(st.source_mode)
          }
        } catch {
          // State fetch retry handled below
        }
        await refreshLists()
        return
      }

      if (probe.reason === 'permission_denied') {
        setBackendStatus('permission_denied')
      } else if (probe.reason === 'permission_prompt_required') {
        setBackendStatus('permission_required')
      } else {
        setBackendStatus('disconnected')
      }
      setBackendError(probe.error || 'Local FastAPI inference backend is unavailable.')
    },
    [refreshLists]
  )

  const checkBackendHealth = useCallback(
    async (candidateUrl = '', opts = { userInitiated: true }) => {
      setBackendStatus('checking')
      const probe = await testBackendConnection(candidateUrl, 4500, {
        userInitiated: Boolean(opts?.userInitiated ?? true),
      })
      await applyProbeOutcome(probe)
      if (probe.ok) {
        setBackendReconnectSeq((n) => n + 1)
      }
      return probe
    },
    [applyProbeOutcome]
  )

  useEffect(() => {
    let alive = true
    let permObjRef = null

    testBackendConnection('', 4500, { userInitiated: false }).then(async (probe) => {
      if (!alive) return
      await applyProbeOutcome(probe)
    })

    queryLocalNetworkPermission().then((perm) => {
      if (!alive) return
      setLnaPermission(perm.state)
      if (perm.statusObj) {
        permObjRef = perm.statusObj
        permObjRef.onchange = () => {
          if (!alive) return
          const nextState = permObjRef.state || 'unknown'
          setLnaPermission(nextState)
          if (nextState === 'granted') {
            checkBackendHealth('', { userInitiated: false })
          } else if (nextState === 'denied') {
            setBackendStatus('permission_denied')
          }
        }
      }
    })

    return () => {
      alive = false
      if (permObjRef) permObjRef.onchange = null
    }
  }, [applyProbeOutcome, checkBackendHealth])

  // Automatic background reconnect probe when disconnected and browser permission allows
  useEffect(() => {
    if (backendStatus === 'connected' || backendStatus === 'checking') return undefined
    if (isRemoteHostedOrigin() && (lnaPermission === 'prompt' || lnaPermission === 'denied')) {
      return undefined
    }
    const id = setInterval(() => {
      testBackendConnection('', 3500, { userInitiated: false }).then((probe) => {
        if (probe.ok) {
          applyProbeOutcome(probe)
          setBackendReconnectSeq((n) => n + 1)
        } else {
          setLastCheckedAt(new Date().toLocaleTimeString())
          if (probe.permissionState) setLnaPermission(probe.permissionState)
        }
      })
    }, 5000)
    return () => clearInterval(id)
  }, [backendStatus, lnaPermission, applyProbeOutcome])

  // WebSocket lifecycle gated by LNA permission when remotely hosted
  useEffect(() => {
    if (isRemoteHostedOrigin() && backendStatus !== 'connected' && lnaPermission !== 'granted') {
      if (wsRef.current) {
        wsRef.current.onclose = null
        wsRef.current.close()
        wsRef.current = null
      }
      return undefined
    }

    let alive = true
    const connectWs = () => {
      const ws = new WebSocket(getWsUrl())
      wsRef.current = ws
      ws.onopen = () => {
        setWsConnected(true)
        setBackendStatus('connected')
        setBackendError('')
        if (pendingStreamCmdRef.current) {
          ws.send(JSON.stringify(pendingStreamCmdRef.current))
          pendingStreamCmdRef.current = null
        }
      }
      ws.onclose = () => {
        setWsConnected(false)
        if (alive) {
          if (wsReconnectTimerRef.current) clearTimeout(wsReconnectTimerRef.current)
          wsReconnectTimerRef.current = setTimeout(connectWs, 3000)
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
  }, [refreshLists, backendReconnectSeq, backendStatus, lnaPermission])

  const handleUploadImage = async (file) => {
    setActiveMode('image')
    setBusy(true)
    setErrorBanner('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      const res = await apiFetch(apiUrl('/api/infer/image'), { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Image upload failed')
      setBackendStatus('connected')
      if (data?.state) setState(data.state)
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
      if (/failed to fetch|networkerror/i.test(String(err?.message || ''))) {
        checkBackendHealth('', { userInitiated: true })
      }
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
      const res = await apiFetch(apiUrl('/api/infer/image'), { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Sample image failed')
      setBackendStatus('connected')
      if (data?.state) setState(data.state)
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
      if (/failed to fetch|networkerror/i.test(String(err?.message || ''))) {
        checkBackendHealth('', { userInitiated: true })
      }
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
      const res = await apiFetch(apiUrl('/api/upload/video'), { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Video upload failed')
      setBackendStatus('connected')
      if (data?.state) setState(data.state)
      await refreshLists()
      return data
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
      if (/failed to fetch|networkerror/i.test(String(err?.message || ''))) {
        checkBackendHealth('', { userInitiated: true })
      }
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
    if (backendUrlOverride !== undefined) {
      setApiBaseUrl(backendUrlOverride)
      setBackendReconnectSeq((n) => n + 1)
    }
    const res = await apiFetch(apiUrl('/api/settings'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    })
    const data = await res.json()
    if (!res.ok) {
      throw new Error(data?.detail || 'Failed to apply settings')
    }
    if (data?.ok) {
      setBackendStatus('connected')
      setBackendError('')
      const st = await apiFetch(apiUrl('/api/state')).then((r) => r.json())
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
      const res = await apiFetch(apiUrl('/api/hitl/flag'), {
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
      setErrorBanner(formatNetworkError(err))
      return false
    }
  }

  const handleVerifyHitl = async (payload) => {
    try {
      const res = await apiFetch(apiUrl('/api/hitl/verify'), {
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
      setErrorBanner(formatNetworkError(err))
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
      {(backendStatus === 'disconnected' ||
        backendStatus === 'permission_required' ||
        backendStatus === 'permission_denied') && (
        <div
          className={`bg-[#101010] border-b px-4 py-2 text-xs text-[#FFFFFF] ${
            backendStatus === 'permission_required' ? 'border-[#D9A441]/60' : 'border-[#EF4444]/50'
          }`}
        >
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 min-w-0">
              <span
                className={`w-2 h-2 rounded-full shrink-0 ${
                  backendStatus === 'permission_required' ? 'bg-[#D9A441]' : 'bg-[#EF4444]'
                }`}
              />
              <span className="font-semibold text-[#F0BD55]">
                {backendStatus === 'permission_required'
                  ? 'Local Network Permission Required'
                  : backendStatus === 'permission_denied'
                    ? 'Chrome Local Network Access Denied'
                    : 'Local AI Backend Offline'}
              </span>
              <span className="text-[#A3A3A3] truncate">
                {backendError || `Connect your local GPU/CPU FastAPI backend at ${getDisplayApiBaseUrl()}`}
              </span>
              {lastCheckedAt && (
                <span className="hidden md:inline font-mono text-[10px] text-[#737373] shrink-0">
                  • Checked {lastCheckedAt}
                </span>
              )}
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={() => checkBackendHealth('', { userInitiated: true })}
                className="px-2.5 py-1 rounded-[6px] bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] font-semibold transition-colors duration-200"
              >
                {backendStatus === 'permission_required'
                  ? 'Connect Local Backend'
                  : backendStatus === 'permission_denied'
                    ? 'Retry After Allowing'
                    : 'Retry Local Connection'}
              </button>
              <button
                type="button"
                onClick={() => setShowLocalGuide((v) => !v)}
                className="px-2.5 py-1 rounded-[6px] bg-[#151515] hover:bg-[#202020] border border-[#292929] text-[#FFFFFF] transition-colors duration-200"
              >
                {showLocalGuide ? 'Hide Setup' : 'Local Setup Guide'}
              </button>
              <button
                type="button"
                onClick={() => setActiveTab('settings')}
                className="px-2.5 py-1 rounded-[6px] bg-[#151515] hover:bg-[#202020] border border-[#D9A441]/40 text-[#F0BD55] transition-colors duration-200"
              >
                Backend URL
              </button>
            </div>
          </div>
          {(showLocalGuide || backendStatus === 'permission_denied') && (
            <div className="mt-2 pt-2 border-t border-[#292929] text-[11px] text-[#A3A3A3] space-y-1.5">
              {backendStatus === 'permission_denied' && (
                <div className="bg-[#150A0A] border border-[#EF4444]/40 rounded-[8px] px-3 py-2 text-[#FFFFFF]">
                  <strong className="text-[#EF4444]">How to unblock Chrome Local Network Access:</strong> Click the Site
                  Settings / Tune icon to the left of the browser URL bar → open <strong>Site settings</strong> → set{' '}
                  <strong>Local network access</strong> (or <strong>Loopback network</strong>) to <strong>Allow</strong> →
                  click <strong>Retry After Allowing</strong>.
                </div>
              )}
              <div>
                Vision keeps all AI inference &amp; video processing local on your computer ({isRemoteHostedOrigin() ? `target ${DEFAULT_LOCAL_BACKEND_URL}` : 'same-origin'}). Run on Windows/Linux/macOS:
              </div>
              <pre className="bg-[#080808] border border-[#292929] rounded-[8px] px-3 py-2 text-[10.5px] font-mono text-[#FFFFFF] overflow-x-auto">
{`pip install -r requirements.txt
python -m uvicorn backend.server:app --host 127.0.0.1 --port 8080`}
              </pre>
            </div>
          )}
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
            wsConnected={wsConnected && (!isRemoteHostedOrigin() || backendStatus === 'connected' || lnaPermission === 'granted')}
            onSendCameraFrame={handleSendCameraFrame}
            onResetCamera={handleResetCamera}
            onSwitchProcessingMode={handleSwitchProcessingMode}
            onSelectObjectModel={handleSelectObjectModel}
            onFlagHitl={handleFlagHitl}
            onNavigateTab={setActiveTab}
            backendStatus={backendStatus}
            lnaPermission={lnaPermission}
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
            onTestBackendConnection={(url) => checkBackendHealth(url, { userInitiated: true })}
            backendStatus={backendStatus}
            backendError={backendError}
            lnaPermission={lnaPermission}
            backendLatencyMs={backendLatencyMs}
            lastCheckedAt={lastCheckedAt}
            hitlData={hitlData}
            onVerifyHitl={handleVerifyHitl}
          />
        )}
      </div>
    </div>
  )
}
