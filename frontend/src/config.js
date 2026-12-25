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

export async function testBackendConnection(candidateUrl = '', timeoutMs = 4500) {
  const trimmed = (candidateUrl || '').trim()
  if (trimmed && !normalizeBackendUrl(trimmed)) {
    return {
      ok: false,
      url: trimmed,
      error: 'Invalid backend URL. Use http://127.0.0.1:8080 or another valid http/https URL.',
    }
  }
  const explicit = normalizeBackendUrl(trimmed)
  const base = explicit || getApiBaseUrl()
  const targetUrl = base ? `${base}/api/health` : '/api/health'
  const displayUrl = base || (typeof window !== 'undefined' ? window.location.origin : DEFAULT_LOCAL_BACKEND_URL)
  const ctrl = new AbortController()
  const timer = setTimeout(() => ctrl.abort(), timeoutMs)
  try {
    const res = await fetch(targetUrl, {
      method: 'GET',
      mode: 'cors',
      signal: ctrl.signal,
    })
    const contentType = (res.headers.get('content-type') || '').toLowerCase()
    if (!res.ok) {
      return {
        ok: false,
        url: displayUrl,
        error: `Local backend returned HTTP ${res.status}.`,
      }
    }
    if (!contentType.includes('application/json')) {
      return {
        ok: false,
        url: displayUrl,
        error: 'Target did not return FastAPI JSON (ensure backend/server.py is running at this URL).',
      }
    }
    const data = await res.json()
    if (!data || data.ok !== true || !data.hardware) {
      return {
        ok: false,
        url: displayUrl,
        error: 'Unexpected /api/health payload returned by target server.',
      }
    }
    return { ok: true, url: displayUrl, data }
  } catch (err) {
    const timedOut = err?.name === 'AbortError'
    const hint = isRemoteHostedOrigin()
      ? `Start the local FastAPI backend on ${displayUrl} and allow local-network permission if your browser prompts.`
      : `Start the local FastAPI backend on ${base || DEFAULT_LOCAL_BACKEND_URL}.`
    return {
      ok: false,
      url: displayUrl,
      error: timedOut
        ? `Health check timed out after ${timeoutMs}ms. ${hint}`
        : `${err?.message || 'Unable to connect to local backend.'} ${hint}`,
    }
  } finally {
    clearTimeout(timer)
  }
}
