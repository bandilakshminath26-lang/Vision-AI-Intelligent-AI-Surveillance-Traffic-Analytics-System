export function getApiBaseUrl() {
  const saved = typeof window !== 'undefined' ? window.localStorage.getItem('visionguard_api_base') : ''
  const envBase = import.meta.env?.VITE_API_BASE_URL || ''
  return (saved || envBase || '').trim().replace(/\/+$/, '')
}

export function setApiBaseUrl(url) {
  const cleaned = (url || '').trim().replace(/\/+$/, '')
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
