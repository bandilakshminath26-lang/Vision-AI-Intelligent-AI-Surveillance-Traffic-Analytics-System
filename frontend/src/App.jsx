import React, { useCallback, useEffect, useRef, useState } from 'react'
import {
  DEFAULT_LOCAL_ENGINE_URL,
  apiFetch,
  apiUrl,
  consumeUrlPairingParams,
  getApiBaseUrl,
  getAuthToken,
  getDisplayApiBaseUrl,
  getWsUrl,
  pairWithLocalEngine,
  setApiBaseUrl,
  setAuthToken,
  testBackendConnection,
  uploadFileWithProgress,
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

function LocalConnectAndAuthModal({ required, pairingEnabled, onClose, onAuthSuccess }) {
  const [mode, setMode] = useState(pairingEnabled ? 'pair' : 'setup')
  const [engineUrl, setEngineUrl] = useState(() => getApiBaseUrl() || DEFAULT_LOCAL_ENGINE_URL)
  const [pairCode, setPairCode] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [fullName, setFullName] = useState('')
  const [submitting, setSubmitting] = useState(false)
  const [errMsg, setErrMsg] = useState('')

  const handlePairSubmit = async (e) => {
    e.preventDefault()
    setErrMsg('')
    setSubmitting(true)
    try {
      const data = await pairWithLocalEngine(pairCode, engineUrl)
      onAuthSuccess(data.user)
    } catch (err) {
      setErrMsg(err?.message || 'Unable to pair with VisionGuard Local Engine.')
    } finally {
      setSubmitting(false)
    }
  }

  const handleCloudAuthSubmit = async (e) => {
    e.preventDefault()
    setErrMsg('')
    setSubmitting(true)
    try {
      const endpoint = mode === 'register' ? '/api/auth/register' : '/api/auth/login'
      const body = mode === 'register' ? { email, password, full_name: fullName } : { email, password }
      const res = await apiFetch(apiUrl(endpoint), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      })
      const data = await res.json()
      if (!res.ok) {
        throw new Error(data?.detail || 'Authentication failed')
      }
      setAuthToken(data.access_token)
      onAuthSuccess(data.user)
    } catch (err) {
      setErrMsg(err?.message || 'Authentication request failed.')
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <div className="fixed inset-0 z-50 bg-black/85 backdrop-blur-sm flex items-center justify-center p-4">
      <div className="w-full max-w-lg bg-[#101010] border border-[#292929] rounded-[14px] p-6 space-y-4 shadow-2xl">
        <div className="flex items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-[#FFFFFF]">
              {mode === 'pair'
                ? 'Pair Your VisionGuard Local GPU Engine'
                : mode === 'setup'
                  ? 'Run Inference on Your Own Computer GPU'
                  : mode === 'login'
                    ? 'Sign In to Backend Session'
                    : 'Create Backend Operator Account'}
            </h2>
            <p className="text-xs text-[#A3A3A3] mt-0.5">
              Zero cloud uploads: videos, models, NVIDIA CUDA, Intel OpenVINO iGPU, and ANPR run locally on your hardware.
            </p>
          </div>
          {!required && (
            <button
              type="button"
              onClick={onClose}
              className="text-xs text-[#737373] hover:text-[#FFFFFF] px-2 py-1"
            >
              Close
            </button>
          )}
        </div>

        <div className="grid grid-cols-3 gap-1 bg-[#080808] border border-[#292929] p-1 rounded-[8px] text-xs">
          <button
            type="button"
            onClick={() => {
              setMode('pair')
              setErrMsg('')
            }}
            className={`py-1.5 rounded-[6px] font-semibold transition-colors ${
              mode === 'pair' ? 'bg-[#D9A441] text-[#000000]' : 'text-[#A3A3A3] hover:text-[#FFFFFF]'
            }`}
          >
            Pair Local Engine
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('setup')
              setErrMsg('')
            }}
            className={`py-1.5 rounded-[6px] font-semibold transition-colors ${
              mode === 'setup' ? 'bg-[#D9A441] text-[#000000]' : 'text-[#A3A3A3] hover:text-[#FFFFFF]'
            }`}
          >
            Install &amp; Run Guide
          </button>
          <button
            type="button"
            onClick={() => {
              setMode('login')
              setErrMsg('')
            }}
            className={`py-1.5 rounded-[6px] font-semibold transition-colors ${
              mode === 'login' || mode === 'register'
                ? 'bg-[#D9A441] text-[#000000]'
                : 'text-[#A3A3A3] hover:text-[#FFFFFF]'
            }`}
          >
            Account Login
          </button>
        </div>

        {mode === 'pair' && (
          <form onSubmit={handlePairSubmit} className="space-y-3 text-xs">
            <label className="block">
              <span className="text-[#A3A3A3] font-medium">Local Engine Loopback Address</span>
              <input
                type="url"
                required
                value={engineUrl}
                onChange={(e) => setEngineUrl(e.target.value)}
                placeholder="http://127.0.0.1:8080"
                className="mt-1 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 font-mono text-[#FFFFFF]"
              />
            </label>
            <label className="block">
              <span className="text-[#A3A3A3] font-medium">One-Time Engine Pairing Code</span>
              <input
                type="text"
                required
                value={pairCode}
                onChange={(e) => setPairCode(e.target.value)}
                placeholder="Paste pairing code printed by local_engine launcher"
                className="mt-1 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 font-mono text-[#FFFFFF]"
              />
            </label>

            {errMsg && (
              <div className="bg-[#150A0A] border border-[#EF4444]/50 rounded-[8px] px-3 py-2 text-[#EF4444]">
                {errMsg}
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="w-full bg-[#D9A441] hover:bg-[#F0BD55] disabled:opacity-50 text-[#000000] font-semibold py-2 rounded-[8px] transition-colors"
            >
              {submitting ? 'Pairing...' : 'Pair & Connect Local GPU Engine'}
            </button>
          </form>
        )}

        {mode === 'setup' && (
          <div className="space-y-3 text-xs text-[#A3A3A3]">
            <div className="bg-[#080808] border border-[#292929] rounded-[10px] p-3 space-y-2">
              <div className="font-semibold text-[#FFFFFF]">1. Windows Install &amp; Launch (PowerShell)</div>
              <pre className="bg-[#151515] border border-[#292929] rounded-[6px] p-2 font-mono text-[10.5px] text-[#F0BD55] overflow-x-auto">
{`powershell -ExecutionPolicy Bypass -File local_engine\\install.ps1
python -m local_engine.launcher`}
              </pre>
            </div>
            <div className="bg-[#080808] border border-[#292929] rounded-[10px] p-3 space-y-2">
              <div className="font-semibold text-[#FFFFFF]">2. Linux / macOS Install &amp; Launch</div>
              <pre className="bg-[#151515] border border-[#292929] rounded-[6px] p-2 font-mono text-[10.5px] text-[#F0BD55] overflow-x-auto">
{`bash local_engine/install.sh
python3 -m local_engine.launcher`}
              </pre>
            </div>
            <div className="bg-[#080808] border border-[#292929] rounded-[10px] p-3 space-y-1">
              <div className="font-semibold text-[#FFFFFF]">3. Browser Permission</div>
              <p>
                The launcher prints a 1-click browser link on <span className="font-mono text-[#FFFFFF]">127.0.0.1</span> and auto-detects NVIDIA CUDA, Intel OpenVINO GPU, or CPU. When Chrome asks to allow <span className="text-[#F0BD55]">Local network access</span>, click <span className="text-[#FFFFFF]">Allow</span>.
              </p>
            </div>
          </div>
        )}

        {(mode === 'login' || mode === 'register') && (
          <form onSubmit={handleCloudAuthSubmit} className="space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-1 bg-[#080808] border border-[#292929] p-1 rounded-[8px]">
              <button
                type="button"
                onClick={() => setMode('login')}
                className={`py-1 rounded-[6px] font-semibold ${mode === 'login' ? 'bg-[#202020] text-[#FFFFFF]' : 'text-[#A3A3A3]'}`}
              >
                Sign In
              </button>
              <button
                type="button"
                onClick={() => setMode('register')}
                className={`py-1 rounded-[6px] font-semibold ${mode === 'register' ? 'bg-[#202020] text-[#FFFFFF]' : 'text-[#A3A3A3]'}`}
              >
                Register
              </button>
            </div>
            {mode === 'register' && (
              <label className="block">
                <span className="text-[#A3A3A3] font-medium">Full Name</span>
                <input
                  type="text"
                  required
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Traffic Operations Lead"
                  className="mt-1 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 text-[#FFFFFF]"
                />
              </label>
            )}
            <label className="block">
              <span className="text-[#A3A3A3] font-medium">Email</span>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="operator@domain.com"
                className="mt-1 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 text-[#FFFFFF]"
              />
            </label>
            <label className="block">
              <span className="text-[#A3A3A3] font-medium">Password (min 8 chars)</span>
              <input
                type="password"
                required
                minLength={8}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="••••••••"
                className="mt-1 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 text-[#FFFFFF]"
              />
            </label>

            {errMsg && (
              <div className="bg-[#150A0A] border border-[#EF4444]/50 rounded-[8px] px-3 py-2 text-[#EF4444]">
                {errMsg}
              </div>
            )}

            <button
              type="submit"
              disabled={submitting}
              className="w-full bg-[#D9A441] hover:bg-[#F0BD55] disabled:opacity-50 text-[#000000] font-semibold py-2 rounded-[8px] transition-colors"
            >
              {submitting ? 'Authenticating...' : mode === 'login' ? 'Sign In' : 'Create Account'}
            </button>
          </form>
        )}
      </div>
    </div>
  )
}

export default function App() {
  const [activeTab, setActiveTab] = useState('live')
  const [activeMode, setActiveMode] = useState('image')
  const [mobileOpen, setMobileOpen] = useState(false)
  const [searchQuery, setSearchQuery] = useState('')
  const [state, setState] = useState(null)
  const [healthMeta, setHealthMeta] = useState(null)
  const [samples, setSamples] = useState({ images: [], videos: [] })
  const [benchmarks, setBenchmarks] = useState(null)
  const [recordings, setRecordings] = useState([])
  const [reports, setReports] = useState([])
  const [videoJobs, setVideoJobs] = useState([])
  const [hitlData, setHitlData] = useState({ pending: [], verified: [], promotion_gate: {} })
  const [busy, setBusy] = useState(false)
  const [uploadPct, setUploadPct] = useState(null)
  const [wsConnected, setWsConnected] = useState(false)
  const [backendStatus, setBackendStatus] = useState('checking')
  const [backendError, setBackendError] = useState('')
  const [backendLatencyMs, setBackendLatencyMs] = useState(null)
  const [lastCheckedAt, setLastCheckedAt] = useState(null)
  const [backendReconnectSeq, setBackendReconnectSeq] = useState(0)
  const [authUser, setAuthUser] = useState(null)
  const [authModalOpen, setAuthModalOpen] = useState(false)

  const wsRef = useRef(null)
  const wsReconnectTimerRef = useRef(null)
  const camInFlightRef = useRef(false)
  const camSafetyTimerRef = useRef(null)
  const pendingStreamCmdRef = useRef(null)
  const [errorBanner, setErrorBanner] = useState('')
  const [toastMsg, setToastMsg] = useState('')

  const authRequired = Boolean(healthMeta?.auth_required)

  const showToast = (msg) => {
    setToastMsg(msg)
    setTimeout(() => setToastMsg(''), 3500)
  }

  const formatNetworkError = useCallback((err) => {
    const raw = String(err?.message || err || 'Request failed')
    if (/failed to fetch|networkerror|load failed/i.test(raw)) {
      return `Local AI Engine unreachable at ${getDisplayApiBaseUrl()}. Start local_engine.launcher or allow Chrome local-network access.`
    }
    return raw
  }, [])

  const refreshLists = useCallback(async () => {
    try {
      const fetchJson = async (url) => {
        const res = await apiFetch(url, { retries: 1 })
        const ctype = (res.headers.get('content-type') || '').toLowerCase()
        if (!res.ok || !ctype.includes('application/json')) {
          throw new Error(`Invalid backend response from ${url}`)
        }
        return res.json()
      }
      const [sampRes, recRes, repRes, benchRes, hitlRes, jobRes] = await Promise.all([
        fetchJson(apiUrl('/api/samples')),
        fetchJson(apiUrl('/api/recordings')),
        fetchJson(apiUrl('/api/reports')),
        fetchJson(apiUrl('/api/benchmarks')),
        fetchJson(apiUrl('/api/hitl/samples')),
        fetchJson(apiUrl('/api/jobs')).catch(() => ({ jobs: [] })),
      ])
      setSamples(sampRes)
      setRecordings(recRes.recordings || [])
      setReports(repRes.reports || [])
      setBenchmarks(benchRes)
      setHitlData(hitlRes)
      setVideoJobs(jobRes?.jobs || [])
    } catch {
      // Handled by connection/auth gates cleanly
    }
  }, [])

  const syncAfterHealth = useCallback(
    async (probe) => {
      setLastCheckedAt(new Date().toLocaleTimeString())
      setBackendLatencyMs(probe.latencyMs ?? null)
      if (!probe.ok) {
        setBackendStatus('disconnected')
        setBackendError(probe.error || 'Cloud AI backend is unavailable.')
        return false
      }

      const hData = probe.data || {}
      setHealthMeta(hData)
      setBackendStatus('connected')
      setBackendError('')
      setErrorBanner('')

      const needAuth = Boolean(hData.auth_required)
      if (getAuthToken()) {
        try {
          const meRes = await apiFetch(apiUrl('/api/auth/me'))
          if (meRes.ok) {
            const me = await meRes.json()
            setAuthUser(me.user || null)
          } else {
            setAuthToken('')
            setAuthUser(null)
            if (needAuth) {
              setAuthModalOpen(true)
              return false
            }
          }
        } catch {
          if (needAuth) return false
        }
      } else if (needAuth) {
        setAuthUser(null)
        setAuthModalOpen(true)
        return false
      }

      try {
        const stRes = await apiFetch(apiUrl('/api/state'), { timeoutMs: 45000, retries: 1 })
        const ctype = (stRes.headers.get('content-type') || '').toLowerCase()
        if (stRes.status === 401) {
          setAuthUser(null)
          setAuthModalOpen(true)
          return false
        }
        if (stRes.ok && ctype.includes('application/json')) {
          const st = await stRes.json()
          setState(st)
          if (st.source_mode) setActiveMode(st.source_mode)
        }
      } catch {
        // State warmup retry handled cleanly
      }
      await refreshLists()
      return true
    },
    [refreshLists]
  )

  const checkBackendHealth = useCallback(
    async (candidateUrl = '') => {
      setBackendStatus('checking')
      const probe = await testBackendConnection(candidateUrl)
      const ok = await syncAfterHealth(probe)
      if (ok) {
        setBackendReconnectSeq((n) => n + 1)
      }
      return probe
    },
    [syncAfterHealth]
  )

  useEffect(() => {
    let alive = true
    ;(async () => {
      const urlPair = consumeUrlPairingParams()
      if (urlPair?.pair) {
        try {
          await pairWithLocalEngine(urlPair.pair, urlPair.engine)
        } catch (err) {
          if (alive) setErrorBanner(String(err?.message || 'Pairing link expired or invalid.'))
        }
      }
      const probe = await testBackendConnection()
      if (alive) syncAfterHealth(probe)
    })()
    return () => {
      alive = false
    }
  }, [syncAfterHealth])

  useEffect(() => {
    if (backendStatus !== 'disconnected') return undefined
    const id = setInterval(() => {
      testBackendConnection('', 4500).then((probe) => {
        if (probe.ok) {
          syncAfterHealth(probe)
          setBackendReconnectSeq((n) => n + 1)
        } else {
          setLastCheckedAt(new Date().toLocaleTimeString())
        }
      })
    }, 6000)
    return () => clearInterval(id)
  }, [backendStatus, syncAfterHealth])

  useEffect(() => {
    if (backendStatus !== 'connected') return undefined
    if (authRequired && !authUser) return undefined

    let alive = true
    let retryAttempt = 0
    const connectWs = () => {
      const ws = new WebSocket(getWsUrl())
      wsRef.current = ws
      ws.onopen = () => {
        retryAttempt = 0
        const tok = getAuthToken()
        if (authRequired) {
          if (!tok) {
            ws.close(1008)
            return
          }
          // Authenticate via first WebSocket message (zero token in URL query params)
          ws.send(JSON.stringify({ action: 'auth', token: tok }))
          return
        }
        setWsConnected(true)
        if (pendingStreamCmdRef.current) {
          ws.send(JSON.stringify(pendingStreamCmdRef.current))
          pendingStreamCmdRef.current = null
        }
      }
      ws.onclose = (evt) => {
        setWsConnected(false)
        if (evt?.code === 1008 && authRequired) {
          alive = false
          setAuthToken('')
          setAuthUser(null)
          setAuthModalOpen(true)
          return
        }
        if (alive) {
          const delayMs = Math.min(8000, 1500 * Math.pow(1.5, retryAttempt))
          retryAttempt += 1
          if (wsReconnectTimerRef.current) clearTimeout(wsReconnectTimerRef.current)
          wsReconnectTimerRef.current = setTimeout(connectWs, delayMs)
        }
      }
      ws.onmessage = (evt) => {
        let msg = null
        try {
          msg = JSON.parse(evt.data)
        } catch {
          return
        }
        if (msg.type === 'auth_ok') {
          setWsConnected(true)
          if (pendingStreamCmdRef.current) {
            ws.send(JSON.stringify(pendingStreamCmdRef.current))
            pendingStreamCmdRef.current = null
          }
          return
        }
        if (msg.type === 'auth_error') {
          alive = false
          setAuthToken('')
          setAuthUser(null)
          setAuthModalOpen(true)
          setErrorBanner(msg.detail || 'WebSocket authentication failed.')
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
          if (msg.type === 'completed') refreshLists()
        } else if (msg.type === 'job_update' && msg.job) {
          setVideoJobs((prev) => {
            const idx = prev.findIndex((j) => j.job_id === msg.job.job_id)
            if (idx >= 0) {
              const next = [...prev]
              next[idx] = msg.job
              return next
            }
            return [msg.job, ...prev]
          })
          if (msg.job.status === 'completed') refreshLists()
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
  }, [backendStatus, authRequired, authUser, refreshLists, backendReconnectSeq])

  const handleLogout = async () => {
    try {
      await apiFetch(apiUrl('/api/auth/logout'), { method: 'POST' })
    } catch {
      // Ignore network errors during token clear
    }
    setAuthToken('')
    setAuthUser(null)
    setVideoJobs([])
    setRecordings([])
    if (authRequired) {
      setState(null)
      setAuthModalOpen(true)
    }
    showToast('Signed out')
  }

  const handleAuthSuccess = async (user) => {
    setAuthUser(user)
    setAuthModalOpen(false)
    showToast(`Signed in as ${user?.email}`)
    await checkBackendHealth()
  }

  const handleUploadImage = async (file) => {
    setActiveMode('image')
    setBusy(true)
    setUploadPct(0)
    setErrorBanner('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      const data = await uploadFileWithProgress('/api/infer/image', fd, (pct) => setUploadPct(pct), 60000)
      setBackendStatus('connected')
      if (data?.state) setState(data.state)
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
    } finally {
      setBusy(false)
      setUploadPct(null)
    }
  }

  const handleSelectSampleImage = async (sampleName) => {
    setActiveMode('image')
    setBusy(true)
    setErrorBanner('')
    try {
      const fd = new FormData()
      fd.append('sample_name', sampleName)
      const res = await apiFetch(apiUrl('/api/infer/image'), { method: 'POST', body: fd, timeoutMs: 60000 })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Sample image failed')
      setBackendStatus('connected')
      if (data?.state) setState(data.state)
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
    } finally {
      setBusy(false)
    }
  }

  const handleUploadVideo = async (file, asyncMode = false) => {
    setActiveMode('video')
    setBusy(true)
    setUploadPct(0)
    setErrorBanner('')
    try {
      const fd = new FormData()
      fd.append('file', file)
      if (asyncMode || authRequired) {
        fd.append('async_job', 'true')
      }
      const data = await uploadFileWithProgress('/api/upload/video', fd, (pct) => setUploadPct(pct), 180000)
      setBackendStatus('connected')
      if (data?.state) setState(data.state)
      if (data?.job) {
        setVideoJobs((prev) => [data.job, ...prev.filter((j) => j.job_id !== data.job.job_id)])
        showToast(`Queued background cloud video job ${data.job.job_id}`)
      }
      await refreshLists()
      return data
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
      return null
    } finally {
      setBusy(false)
      setUploadPct(null)
    }
  }

  const handleCancelJob = async (jobId) => {
    try {
      const res = await apiFetch(apiUrl(`/api/jobs/${jobId}/cancel`), { method: 'POST' })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Failed to cancel job')
      if (data?.job) {
        setVideoJobs((prev) => prev.map((j) => (j.job_id === jobId ? data.job : j)))
      }
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
    }
  }

  const handleRetryJob = async (jobId) => {
    try {
      const res = await apiFetch(apiUrl(`/api/jobs/${jobId}/retry`), { method: 'POST' })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail || 'Failed to retry job')
      if (data?.job) {
        setVideoJobs((prev) => prev.map((j) => (j.job_id === jobId ? data.job : j)))
      }
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
    }
  }

  const handleStartVideoStream = (videoId, tracker, stride, maxFrames) => {
    const cmd = { action: 'stream_video', video_id: videoId, tracker, stride, max_frames: maxFrames }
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
        JSON.stringify({ action: 'camera_frame', image_b64: imageB64, frame_idx: frameIdx, track })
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
      timeoutMs: 60000,
    })
    const data = await res.json()
    if (!res.ok) throw new Error(data?.detail || 'Failed to apply settings')
    if (data?.ok) {
      setBackendStatus('connected')
      setBackendError('')
      const st = await apiFetch(apiUrl('/api/state'), { timeoutMs: 45000 }).then((r) => r.json())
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
        accel_backend: healthMeta?.settings?.accel_backend || 'AUTO',
        tracker_type: 'bytetrack',
        obj_conf: 0.25,
        plate_conf: 0.25,
        ocr_min_conf: 0.45,
        ocr_interval: 6,
      }
      await handleSaveSettings({ ...cur, processing_mode: newMode, object_model: cur.object_model || 'auto' })
      showToast(`Switched pipeline to ${newMode.toUpperCase()} mode`)
    } catch (err) {
      setErrorBanner(formatNetworkError(err))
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
        accel_backend: healthMeta?.settings?.accel_backend || 'AUTO',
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
      setErrorBanner(formatNetworkError(err))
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
        authUser={authUser}
        onOpenAuth={() => setAuthModalOpen(true)}
        onLogout={handleLogout}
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
      {backendStatus === 'disconnected' && (
        <div className="bg-[#101010] border-b border-[#EF4444]/50 px-4 py-2 text-xs text-[#FFFFFF] flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <span className="w-2 h-2 rounded-full bg-[#EF4444] shrink-0" />
            <span className="font-semibold text-[#F0BD55]">Local AI Engine Offline</span>
            <span className="text-[#A3A3A3] truncate">
              {backendError || `Unable to reach ${getDisplayApiBaseUrl()}`}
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
              onClick={() => checkBackendHealth()}
              className="px-2.5 py-1 rounded-[6px] bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] font-semibold transition-colors duration-200"
            >
              Retry Local Connection
            </button>
            <button
              type="button"
              onClick={() => setAuthModalOpen(true)}
              className="px-2.5 py-1 rounded-[6px] bg-[#151515] hover:bg-[#202020] border border-[#D9A441]/50 text-[#F0BD55] transition-colors duration-200"
            >
              Connect Local Engine
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('settings')}
              className="px-2.5 py-1 rounded-[6px] bg-[#151515] hover:bg-[#202020] border border-[#292929] text-[#A3A3A3] hover:text-[#FFFFFF] transition-colors duration-200"
            >
              Engine URL
            </button>
          </div>
        </div>
      )}

      {authModalOpen && (
        <LocalConnectAndAuthModal
          key={`${Boolean(healthMeta?.pairing_enabled ?? true)}-${backendStatus}`}
          required={authRequired && !authUser}
          pairingEnabled={Boolean(healthMeta?.pairing_enabled ?? true)}
          onClose={() => setAuthModalOpen(false)}
          onAuthSuccess={handleAuthSuccess}
        />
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
            uploadPct={uploadPct}
            videoJobs={videoJobs}
            onCancelJob={handleCancelJob}
            onRetryJob={handleRetryJob}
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
            backendStatus={backendStatus}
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

        {activeTab === 'recordings' && (
          <RecordingsView
            recordings={recordings}
            videoJobs={videoJobs}
            onCancelJob={handleCancelJob}
            onRetryJob={handleRetryJob}
          />
        )}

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
            healthMeta={healthMeta}
            liveMetrics={{
              latencyMs: state?.latency_ms,
              objDetMs: state?.stage_timings_ms?.obj_det_ms,
              fps: state?.fps,
            }}
            onSaveSettings={handleSaveSettings}
            onTestBackendConnection={checkBackendHealth}
            backendStatus={backendStatus}
            backendError={backendError}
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
