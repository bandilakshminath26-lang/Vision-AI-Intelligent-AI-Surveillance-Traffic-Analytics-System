const API_BASE_KEY = 'visionguard_api_base'
const AUTH_TOKEN_KEY = 'visionguard_auth_token'
export const DEFAULT_LOCAL_ENGINE_URL = 'http://127.0.0.1:8080'

export function isLoopbackHost(hostname) {
  const h = String(hostname || '').trim().toLowerCase()
  return h === '127.0.0.1' || h === 'localhost' || h === '::1' || h === '[::1]'
}

export function isRemoteHttpsOrigin() {
  if (typeof window === 'undefined') return false
  return window.location.protocol === 'https:' && !isLoopbackHost(window.location.hostname)
}

export function normalizeBackendUrl(rawUrl) {
  const cleaned = (rawUrl || '').trim().replace(/\/+$/, '')
  if (!cleaned) return ''
  try {
    const parsed = new URL(cleaned)
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return ''
    }
    return parsed.origin + parsed.pathname.replace(/\/+$/, '')
  } catch {
    return ''
  }
}

export function isLoopbackUrl(rawUrl) {
  const norm = normalizeBackendUrl(rawUrl)
  if (!norm) {
    return typeof window !== 'undefined' && isLoopbackHost(window.location.hostname)
  }
  try {
    return isLoopbackHost(new URL(norm).hostname)
  } catch {
    return false
  }
}

export function getApiBaseUrl() {
  const envBase = normalizeBackendUrl(import.meta.env?.VITE_API_BASE_URL || '')
  const savedRaw = typeof window !== 'undefined' ? window.localStorage.getItem(API_BASE_KEY) : ''
  const saved = normalizeBackendUrl(savedRaw)
  if (saved) return saved
  if (envBase) return envBase
  if (isRemoteHttpsOrigin()) return DEFAULT_LOCAL_ENGINE_URL
  return ''
}

export function getDisplayApiBaseUrl() {
  return getApiBaseUrl() || (typeof window !== 'undefined' ? window.location.origin : DEFAULT_LOCAL_ENGINE_URL)
}

export function setApiBaseUrl(url) {
  const cleaned = normalizeBackendUrl(url)
  if (typeof window !== 'undefined') {
    if (cleaned) window.localStorage.setItem(API_BASE_KEY, cleaned)
    else window.localStorage.removeItem(API_BASE_KEY)
  }
}

export function getAuthToken() {
  if (typeof window === 'undefined') return ''
  try {
    // Purge legacy localStorage persistence cleanly; keep ephemeral tokens in sessionStorage only
    if (window.localStorage.getItem(AUTH_TOKEN_KEY)) {
      window.localStorage.removeItem(AUTH_TOKEN_KEY)
    }
    return (window.sessionStorage.getItem(AUTH_TOKEN_KEY) || '').trim()
  } catch {
    return ''
  }
}

export function setAuthToken(token) {
  if (typeof window === 'undefined') return
  const clean = (token || '').trim()
  try {
    window.localStorage.removeItem(AUTH_TOKEN_KEY)
    if (clean) window.sessionStorage.setItem(AUTH_TOKEN_KEY, clean)
    else window.sessionStorage.removeItem(AUTH_TOKEN_KEY)
  } catch {
    // Ignore restricted storage mode
  }
}

export function consumeUrlPairingParams() {
  if (typeof window === 'undefined') return null
  try {
    const u = new URL(window.location.href)
    const rawHash = (u.hash || '').replace(/^#/, '')
    const hashParams = new URLSearchParams(rawHash)
    const rawEngine = (hashParams.get('engine') || '').trim()
    const rawPair = (hashParams.get('pair') || '').trim()

    const hadLegacyQuery = u.searchParams.has('engine') || u.searchParams.has('pair')
    if (hadLegacyQuery) {
      u.searchParams.delete('engine')
      u.searchParams.delete('pair')
    }

    if (hashParams.has('engine') || hashParams.has('pair') || hadLegacyQuery) {
      // Remove pairing fragment & any legacy query immediately from browser history
      window.history.replaceState({}, document.title, u.pathname + (u.search || ''))
    }

    if (!rawEngine && !rawPair) return null

    if (rawEngine && isLoopbackUrl(rawEngine)) {
      const cleanEngine = normalizeBackendUrl(rawEngine)
      if (cleanEngine) {
        setApiBaseUrl(cleanEngine)
        return { engine: cleanEngine, pair: rawPair }
      }
    }
    return rawPair ? { engine: getApiBaseUrl() || DEFAULT_LOCAL_ENGINE_URL, pair: rawPair } : null
  } catch {
    return null
  }
}

export function apiUrl(path) {
  if (!path) return ''
  if (/^https?:\/\//i.test(path)) return path
  const base = getApiBaseUrl()
  return base ? `${base}${path}` : path
}

export function getWsUrl() {
  const base = getApiBaseUrl()
  if (base) {
    return `${base.replace(/^http:/i, 'ws:').replace(/^https:/i, 'wss:')}/ws/stream`
  }
  const proto = typeof window !== 'undefined' && window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  const host = typeof window !== 'undefined' ? window.location.host : '127.0.0.1:8080'
  return `${proto}//${host}/ws/stream`
}

export async function inspectLocalNetworkPermission() {
  if (typeof navigator === 'undefined' || !navigator.permissions?.query) {
    return 'unknown'
  }
  try {
    const res = await navigator.permissions.query({ name: 'local-network-access' })
    return res?.state || 'unknown'
  } catch {
    return 'unknown'
  }
}

export async function apiFetch(url, options = {}) {
  const { timeoutMs = 15000, retries = 0, headers: customHeaders, ...rest } = options
  const method = String(rest.method || 'GET').toUpperCase()
  const maxAttempts = method === 'GET' ? Math.max(1, 1 + Number(retries || 0)) : 1

  const fetchOpts = { ...rest, method }
  if (isRemoteHttpsOrigin() && isLoopbackUrl(url)) {
    fetchOpts.targetAddressSpace = 'loopback'
  }

  let lastErr = null
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    const ctrl = new AbortController()
    const timer = timeoutMs > 0 ? setTimeout(() => ctrl.abort(), timeoutMs) : null
    const reqHeaders = new Headers(customHeaders || {})
    const token = getAuthToken()
    if (token && !reqHeaders.has('Authorization')) {
      reqHeaders.set('Authorization', `Bearer ${token}`)
    }
    try {
      const res = await fetch(url, {
        ...fetchOpts,
        headers: reqHeaders,
        signal: rest.signal || ctrl.signal,
      })
      if (timer) clearTimeout(timer)
      if (attempt + 1 < maxAttempts && (res.status === 502 || res.status === 503 || res.status === 504)) {
        await new Promise((r) => setTimeout(r, 400 * (attempt + 1)))
        continue
      }
      return res
    } catch (err) {
      if (timer) clearTimeout(timer)
      lastErr = err
      if (attempt + 1 < maxAttempts) {
        await new Promise((r) => setTimeout(r, 400 * (attempt + 1)))
        continue
      }
      throw err
    }
  }
  throw lastErr || new Error('API request failed')
}

export async function pairWithLocalEngine(pairCode, candidateUrl = '') {
  const targetBase = normalizeBackendUrl(candidateUrl) || getApiBaseUrl() || DEFAULT_LOCAL_ENGINE_URL
  if (!isLoopbackUrl(targetBase) && candidateUrl) {
    throw new Error('Local Engine URL must point to a loopback interface (127.0.0.1 or localhost).')
  }
  const res = await apiFetch(`${targetBase}/api/local/pair`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ pair_code: String(pairCode || '').trim() }),
    timeoutMs: 8000,
  })
  const data = await res.json().catch(() => ({}))
  if (!res.ok || !data?.access_token) {
    throw new Error(data?.detail || `Local Engine pairing failed (HTTP ${res.status}).`)
  }
  setApiBaseUrl(targetBase)
  setAuthToken(data.access_token)
  return data
}

export function uploadFileWithProgress(path, formData, onProgress = null, timeoutMs = 120000) {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest()
    xhr.open('POST', apiUrl(path), true)
    xhr.timeout = timeoutMs
    const token = getAuthToken()
    if (token) {
      xhr.setRequestHeader('Authorization', `Bearer ${token}`)
    }
    if (onProgress && xhr.upload) {
      xhr.upload.onprogress = (evt) => {
        if (evt.lengthComputable && evt.total > 0) {
          onProgress(Math.min(100, Math.round((evt.loaded / evt.total) * 100)))
        }
      }
    }
    xhr.onload = () => {
      let data = null
      try {
        data = JSON.parse(xhr.responseText || '{}')
      } catch {
        data = null
      }
      if (xhr.status >= 200 && xhr.status < 300 && data) {
        resolve(data)
      } else {
        reject(new Error(data?.detail || `Upload failed with HTTP ${xhr.status}`))
      }
    }
    xhr.onerror = () => reject(new Error('Network error communicating with VisionGuard Local Engine.'))
    xhr.ontimeout = () => reject(new Error(`Upload timed out after ${Math.round(timeoutMs / 1000)}s.`))
    xhr.send(formData)
  })
}

export async function testBackendConnection(candidateUrl = '', timeoutMs = 6000) {
  const trimmed = (candidateUrl || '').trim()
  if (trimmed && !normalizeBackendUrl(trimmed)) {
    return {
      ok: false,
      reason: 'invalid_url',
      latencyMs: null,
      url: trimmed,
      error: 'Invalid Local Engine URL. Example: http://127.0.0.1:8080',
    }
  }

  const explicit = normalizeBackendUrl(trimmed)
  const base = explicit || getApiBaseUrl()
  const targetUrl = base ? `${base}/api/health` : '/api/health'
  const displayUrl = base || (typeof window !== 'undefined' ? window.location.origin : DEFAULT_LOCAL_ENGINE_URL)
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now()
  try {
    const res = await apiFetch(targetUrl, {
      method: 'GET',
      timeoutMs,
      retries: 1,
    })
    const latencyMs = Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0)
    const contentType = (res.headers.get('content-type') || '').toLowerCase()
    if (!res.ok) {
      return {
        ok: false,
        reason: 'http_error',
        latencyMs,
        url: displayUrl,
        error: `Local Engine returned HTTP ${res.status}.`,
      }
    }
    if (!contentType.includes('application/json')) {
      return {
        ok: false,
        reason: 'non_json_response',
        latencyMs,
        url: displayUrl,
        error: 'Endpoint did not return JSON. Verify the VisionGuard Local Engine is running at this port.',
      }
    }
    const data = await res.json()
    if (!data || data.ok !== true || !data.hardware) {
      return {
        ok: false,
        reason: 'invalid_health_payload',
        latencyMs,
        url: displayUrl,
        error: 'Unexpected /api/health payload returned by Local Engine.',
      }
    }
    return {
      ok: true,
      reason: 'connected',
      latencyMs,
      url: displayUrl,
      data,
    }
  } catch (err) {
    const latencyMs = Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0)
    const timedOut = err?.name === 'AbortError'
    const lnaPerm = isRemoteHttpsOrigin() && isLoopbackUrl(displayUrl) ? await inspectLocalNetworkPermission() : 'unknown'
    if (lnaPerm === 'denied') {
      return {
        ok: false,
        reason: 'lna_denied',
        latencyMs,
        url: displayUrl,
        error:
          'Chrome Local Network Access Denied — Click the tune/lock icon beside the URL bar, allow Local network access for this site, and Retry Local Connection.',
      }
    }
    return {
      ok: false,
      reason: timedOut ? 'timeout' : 'unreachable',
      latencyMs,
      url: displayUrl,
      error: timedOut
        ? `Local Engine health check timed out after ${timeoutMs}ms.`
        : `Start the VisionGuard Local Engine on your computer (${displayUrl}) and allow local-network access if your browser prompts.`,
    }
  }
}
