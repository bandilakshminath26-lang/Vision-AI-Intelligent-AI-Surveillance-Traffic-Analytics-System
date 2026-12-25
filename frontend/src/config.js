export const DEFAULT_LOCAL_BACKEND_URL = 'http://127.0.0.1:8080'

export function isRemoteHostedOrigin() {
  if (typeof window === 'undefined') return false
  const host = (window.location.hostname || '').toLowerCase()
  if (!host || host === 'localhost' || host === '127.0.0.1' || host === '::1') return false
  return window.location.protocol !== 'file:'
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

export function isLoopbackTarget(urlOrPath) {
  if (!urlOrPath) return false
  try {
    const resolved = new URL(
      urlOrPath,
      typeof window !== 'undefined' ? window.location.origin : DEFAULT_LOCAL_BACKEND_URL
    )
    const h = (resolved.hostname || '').toLowerCase()
    return h === '127.0.0.1' || h === 'localhost' || h === '::1' || h === '[::1]'
  } catch {
    return false
  }
}

export function getApiBaseUrl() {
  const savedRaw = typeof window !== 'undefined' ? window.localStorage.getItem('visionguard_api_base') : ''
  const saved = normalizeBackendUrl(savedRaw)
  if (saved) return saved
  const envBase = normalizeBackendUrl(import.meta.env?.VITE_API_BASE_URL || '')
  if (envBase) return envBase
  if (isRemoteHostedOrigin()) return DEFAULT_LOCAL_BACKEND_URL
  return ''
}

export function getDisplayApiBaseUrl() {
  return getApiBaseUrl() || (typeof window !== 'undefined' ? window.location.origin : DEFAULT_LOCAL_BACKEND_URL)
}

export function setApiBaseUrl(url) {
  const cleaned = normalizeBackendUrl(url)
  if (typeof window !== 'undefined') {
    if (cleaned) window.localStorage.setItem('visionguard_api_base', cleaned)
    else window.localStorage.removeItem('visionguard_api_base')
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
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}/ws/stream`
}

export async function apiFetch(url, options = {}) {
  const fetchOpts = { ...options }
  const isCrossOriginLoopback = isRemoteHostedOrigin() && isLoopbackTarget(url)
  if (isCrossOriginLoopback) {
    fetchOpts.mode = fetchOpts.mode || 'cors'
    fetchOpts.targetAddressSpace = fetchOpts.targetAddressSpace || 'loopback'
  }
  try {
    return await fetch(url, fetchOpts)
  } catch (err) {
    if (fetchOpts.targetAddressSpace && err instanceof TypeError && /targetAddressSpace/i.test(String(err.message || ''))) {
      const fallbackOpts = { ...fetchOpts }
      delete fallbackOpts.targetAddressSpace
      return await fetch(url, fallbackOpts)
    }
    throw err
  }
}

export async function queryLocalNetworkPermission() {
  if (typeof navigator === 'undefined' || !navigator.permissions || typeof navigator.permissions.query !== 'function') {
    return { supported: false, state: 'unknown', name: null, statusObj: null }
  }
  for (const permName of ['loopback-network', 'local-network-access']) {
    try {
      const statusObj = await navigator.permissions.query({ name: permName })
      return {
        supported: true,
        state: statusObj?.state || 'unknown',
        name: permName,
        statusObj,
      }
    } catch {
      // Try next standard Chrome LNA permission descriptor
    }
  }
  return { supported: false, state: 'unknown', name: null, statusObj: null }
}

export async function testBackendConnection(candidateUrl = '', timeoutMs = 4500, { userInitiated = false } = {}) {
  const trimmed = (candidateUrl || '').trim()
  if (trimmed && !normalizeBackendUrl(trimmed)) {
    return {
      ok: false,
      reason: 'invalid_url',
      permissionState: 'unknown',
      latencyMs: null,
      url: trimmed,
      error: 'Invalid backend URL. Use http://127.0.0.1:8080 or another valid http/https URL.',
    }
  }

  const explicit = normalizeBackendUrl(trimmed)
  const base = explicit || getApiBaseUrl()
  const targetUrl = base ? `${base}/api/health` : '/api/health'
  const displayUrl = base || (typeof window !== 'undefined' ? window.location.origin : DEFAULT_LOCAL_BACKEND_URL)
  const crossLoopback = isRemoteHostedOrigin() && isLoopbackTarget(targetUrl)

  const permBefore = crossLoopback
    ? await queryLocalNetworkPermission()
    : { supported: false, state: 'granted', statusObj: null }

  if (crossLoopback && permBefore.state === 'denied') {
    return {
      ok: false,
      reason: 'permission_denied',
      permissionState: 'denied',
      latencyMs: null,
      url: displayUrl,
      error:
        'Chrome Local Network Access permission is blocked for this site. Open Site Settings (tune/lock icon in the address bar), set "Local network access" / "Apps on device" to Allow, then click Retry.',
    }
  }

  if (crossLoopback && !userInitiated && permBefore.state === 'prompt') {
    return {
      ok: false,
      reason: 'permission_prompt_required',
      permissionState: 'prompt',
      latencyMs: null,
      url: displayUrl,
      error: `Browser permission is required before this HTTPS page can connect to ${displayUrl}. Click "Connect Local Backend" and choose Allow.`,
    }
  }

  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), timeoutMs)
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now()
  try {
    const res = await apiFetch(targetUrl, {
      method: 'GET',
      signal: ctrl.signal,
    })
    const latencyMs = Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0)
    const contentType = (res.headers.get('content-type') || '').toLowerCase()
    if (!res.ok) {
      return {
        ok: false,
        reason: 'http_error',
        permissionState: permBefore.state,
        latencyMs,
        url: displayUrl,
        error: `Local backend returned HTTP ${res.status}.`,
      }
    }
    if (!contentType.includes('application/json')) {
      return {
        ok: false,
        reason: 'non_json_response',
        permissionState: permBefore.state,
        latencyMs,
        url: displayUrl,
        error: 'Target did not return FastAPI JSON (ensure backend/server.py is running at this URL).',
      }
    }
    const data = await res.json()
    if (!data || data.ok !== true || !data.hardware) {
      return {
        ok: false,
        reason: 'invalid_health_payload',
        permissionState: permBefore.state,
        latencyMs,
        url: displayUrl,
        error: 'Unexpected /api/health payload returned by target server.',
      }
    }
    const permAfter = crossLoopback ? await queryLocalNetworkPermission() : permBefore
    return {
      ok: true,
      reason: 'connected',
      permissionState: permAfter.state,
      latencyMs,
      url: displayUrl,
      data,
    }
  } catch (err) {
    const latencyMs = Math.round((typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0)
    const permAfter = crossLoopback ? await queryLocalNetworkPermission() : permBefore
    if (crossLoopback && permAfter.state === 'denied') {
      return {
        ok: false,
        reason: 'permission_denied',
        permissionState: 'denied',
        latencyMs,
        url: displayUrl,
        error:
          'Local Network Access permission was denied. Enable "Local network access" in Chrome Site Settings for this Vercel URL and click Retry.',
      }
    }
    const timedOut = err?.name === 'AbortError'
    const hint = crossLoopback
      ? `Start backend/server.py on ${displayUrl} and click Allow if Chrome prompts for local network access.`
      : `Ensure FastAPI backend/server.py is running on ${base || DEFAULT_LOCAL_BACKEND_URL}.`
    return {
      ok: false,
      reason: timedOut ? 'timeout' : 'unreachable',
      permissionState: permAfter.state,
      latencyMs,
      url: displayUrl,
      error: timedOut
        ? `Health check timed out after ${timeoutMs}ms. ${hint}`
        : `Could not reach ${displayUrl} (${err?.message || 'network blocked or backend stopped'}). ${hint}`,
    }
  } finally {
    clearTimeout(timer)
  }
}
