import React, { useEffect, useState } from 'react'
import {
  apiUrl,
  getApiBaseUrl,
  getDisplayApiBaseUrl,
} from '../config'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  AlertTriangle,
  Camera,
  Check,
  CheckCircle2,
  CreditCard,
  Download,
  FileText,
  Image as ImageIcon,
  PlaySquare,
  Save,
  Search,
  Sliders,
  Trash2,
  Video,
} from 'lucide-react'

const CHART_TOOLTIP_STYLE = {
  backgroundColor: '#101010',
  borderColor: '#292929',
  borderRadius: '8px',
  color: '#FFFFFF',
  fontSize: '12px',
}

export function CamerasView({ state, onJumpLive }) {
  const previews = state?.source_previews || {}
  const items = [
    {
      mode: 'image',
      title: 'Image Upload Pipeline',
      desc: 'Supports JPG, JPEG, PNG, and WebP with EXIF orientation normalization.',
      icon: ImageIcon,
    },
    {
      mode: 'video',
      title: 'Video Processing Pipeline',
      desc: 'Frame-by-frame detection + ByteTrack/BoT-SORT tracking + annotated MP4 export.',
      icon: Video,
    },
    {
      mode: 'camera',
      title: 'Live Browser Camera Feed',
      desc: 'Captures webcam frames via MediaDevices WebRTC and streams over FastAPI WebSocket.',
      icon: Camera,
    },
  ]

  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#000000] space-y-5">
      <div>
        <h2 className="text-lg font-bold text-[#FFFFFF]">Connected Input Pipelines</h2>
        <p className="text-xs text-[#A3A3A3] mt-1">
          Hardware: {state?.hardware?.device_name || 'CPU Local Execution'} ({state?.hardware?.active_backend || 'CPU'}) • Object Model:{' '}
          {state?.settings?.object_model} • Tracker: {state?.settings?.tracker_type}
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {items.map((it) => {
          const Icon = it.icon
          const p = previews[it.mode] || {}
          const isActive = p.status === 'active'
          return (
            <div
              key={it.mode}
              className="bg-[#101010] border border-[#292929] hover:border-[#D9A441]/50 rounded-[12px] overflow-hidden flex flex-col transition-colors duration-200"
            >
              <div className="h-44 bg-[#080808] flex items-center justify-center relative border-b border-[#292929]">
                {p.preview_b64 ? (
                  <img src={p.preview_b64} alt={it.title} className="w-full h-full object-cover" />
                ) : (
                  <Icon className="w-10 h-10 text-[#737373]" />
                )}
                <span
                  className={`absolute top-2.5 right-2.5 text-[10px] font-semibold uppercase px-2 py-0.5 rounded-full bg-[#080808]/90 border ${
                    isActive
                      ? 'text-[#00D68F] border-[#00D68F]/40'
                      : 'text-[#A3A3A3] border-[#292929]'
                  }`}
                >
                  {p.status || 'idle'}
                </span>
              </div>
              <div className="p-4 flex-1 flex flex-col justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-[#FFFFFF]">{it.title}</h3>
                  <p className="text-xs text-[#A3A3A3] mt-1">{it.desc}</p>
                </div>
                <button
                  type="button"
                  onClick={() => onJumpLive(it.mode)}
                  className="w-full bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] text-xs font-semibold py-2 rounded-[8px] transition-colors duration-200"
                >
                  Open in Live View
                </button>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

export function AnalyticsView({ state, benchmarks }) {
  const history = state?.analytics_history || []
  const yolo11Coco = benchmarks?.coco?.models || []
  const yolo26Coco = benchmarks?.coco_yolo26?.yolo26_coco_models || []
  const cocoModels = [...yolo11Coco, ...yolo26Coco].map((m) => ({
    name: m.model_tag,
    mAP50: Number((m.map50 * 100).toFixed(1)),
    mAP50_95: Number((m.map50_95 * 100).toFixed(1)),
    Precision: Number((m.precision * 100).toFixed(1)),
  }))

  const plateSource =
    benchmarks?.plate_yolo26?.all_experiments || benchmarks?.plate_detector?.experiments || []
  const plateExps = plateSource.map((e) => ({
    name: e.experiment_name.replace(/_416.*/, '').slice(0, 14),
    'Val mAP@50': Number((e.val_map50 * 100).toFixed(1)),
    'Val mAP@50-95': Number((e.val_map50_95 * 100).toFixed(1)),
  }))

  const dets = state?.recent_detections || []
  const plates = state?.plate_records || []
  const confDist = [
    { band: '>= 0.85', Objects: dets.filter((d) => d.confidence >= 0.85).length, Plates: plates.filter((p) => p.ocr_confidence >= 0.85).length },
    { band: '0.60 - 0.84', Objects: dets.filter((d) => d.confidence >= 0.6 && d.confidence < 0.85).length, Plates: plates.filter((p) => p.ocr_confidence >= 0.6 && p.ocr_confidence < 0.85).length },
    { band: '< 0.60', Objects: dets.filter((d) => d.confidence < 0.6).length, Plates: plates.filter((p) => p.ocr_confidence < 0.6).length },
  ]
  const plateStatusDist = [
    { status: 'Confirmed', count: state?.stats?.plate_confirmed ?? 0 },
    { status: 'Uncertain', count: state?.stats?.plate_uncertain ?? 0 },
    { status: 'Unreadable', count: state?.stats?.plate_unreadable ?? 0 },
  ]

  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#000000] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-bold text-[#FFFFFF]">Real-Time Session &amp; Model Benchmark Analytics</h2>
          <p className="text-xs text-[#A3A3A3] mt-1">
            Live stage latency telemetry paired with YOLO11/YOLO26 COCO 2017, IURS plate detection, and PP-OCRv4 benchmarks.
          </p>
        </div>
        <a
          href={apiUrl('/api/export/csv')}
          download="visionguard_detections.csv"
          className="inline-flex items-center gap-1.5 bg-[#151515] hover:bg-[#202020] border border-[#D9A441]/50 text-[#D9A441] hover:text-[#F0BD55] text-xs font-semibold px-3 py-1.5 rounded-[8px] transition-colors duration-200"
        >
          <Download className="w-3.5 h-3.5" />
          Export Session CSV
        </a>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {/* Chart 1: Live Session Detections Timeline */}
        <div className="bg-[#101010] border border-[#292929] rounded-[12px] p-4">
          <h3 className="text-sm font-semibold text-[#FFFFFF] mb-3">Live Session Class Counts per Analyzed Frame</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#292929" />
                <XAxis dataKey="time" stroke="#A3A3A3" fontSize={11} />
                <YAxis stroke="#A3A3A3" fontSize={11} />
                <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: '11px', color: '#A3A3A3' }} />
                <Line type="monotone" dataKey="people" name="People" stroke="#00D68F" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="vehicles" name="Vehicles" stroke="#D9A441" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="buses" name="Buses" stroke="#EF4444" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="plates" name="Plates" stroke="#F0BD55" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 2: Per-Stage Inference Latency Breakdown & FPS */}
        <div className="bg-[#101010] border border-[#292929] rounded-[12px] p-4">
          <h3 className="text-sm font-semibold text-[#FFFFFF] mb-3">Per-Stage Pipeline Latency (ms) &amp; FPS</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#292929" />
                <XAxis dataKey="time" stroke="#A3A3A3" fontSize={11} />
                <YAxis yAxisId="left" stroke="#A3A3A3" fontSize={11} />
                <YAxis yAxisId="right" orientation="right" stroke="#00D68F" fontSize={11} />
                <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: '11px', color: '#A3A3A3' }} />
                <Line yAxisId="left" type="monotone" dataKey="obj_det_ms" name="ObjDet (ms)" stroke="#D9A441" strokeWidth={2} dot={false} />
                <Line yAxisId="left" type="monotone" dataKey="plate_det_ms" name="PlateDet (ms)" stroke="#E5E5E5" strokeWidth={2} dot={false} />
                <Line yAxisId="left" type="monotone" dataKey="ocr_ms" name="OCR (ms)" stroke="#F59E0B" strokeWidth={2} dot={false} />
                <Line yAxisId="right" type="monotone" dataKey="fps" name="FPS" stroke="#00D68F" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 3: Live Confidence Distribution & Plate Recognition Status */}
        <div className="bg-[#101010] border border-[#292929] rounded-[12px] p-4">
          <h3 className="text-sm font-semibold text-[#FFFFFF] mb-3">Confidence Bands &amp; Plate Recognition Status</h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={confDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#292929" />
                <XAxis dataKey="band" stroke="#A3A3A3" fontSize={10} />
                <YAxis stroke="#A3A3A3" fontSize={11} allowDecimals={false} />
                <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: '10px', color: '#A3A3A3' }} />
                <Bar dataKey="Objects" fill="#D9A441" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Plates" fill="#00D68F" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={plateStatusDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#292929" />
                <XAxis dataKey="status" stroke="#A3A3A3" fontSize={10} />
                <YAxis stroke="#A3A3A3" fontSize={11} allowDecimals={false} />
                <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                <Bar dataKey="count" name="Plate Records" fill="#F0BD55" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 4: COCO 2017 YOLO11 vs YOLO26 + Custom Plate Ablation */}
        <div className="bg-[#101010] border border-[#292929] rounded-[12px] p-4">
          <h3 className="text-sm font-semibold text-[#FFFFFF] mb-3">YOLO11 vs YOLO26 COCO Accuracy (%)</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={cocoModels}>
                <CartesianGrid strokeDasharray="3 3" stroke="#292929" />
                <XAxis dataKey="name" stroke="#A3A3A3" fontSize={10} />
                <YAxis stroke="#A3A3A3" fontSize={11} domain={[0, 100]} />
                <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: '11px', color: '#A3A3A3' }} />
                <Bar dataKey="mAP50" fill="#D9A441" radius={[4, 4, 0, 0]} />
                <Bar dataKey="mAP50_95" fill="#737373" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Precision" fill="#00D68F" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 5: Custom Plate Detector Ablation (exp1..exp6) */}
        <div className="bg-[#101010] border border-[#292929] rounded-[12px] p-4 xl:col-span-2">
          <h3 className="text-sm font-semibold text-[#FFFFFF] mb-3">Custom Indian Number Plate Detector Ablation (exp1 – exp6)</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={plateExps}>
                <CartesianGrid strokeDasharray="3 3" stroke="#292929" />
                <XAxis dataKey="name" stroke="#A3A3A3" fontSize={10} />
                <YAxis stroke="#A3A3A3" fontSize={11} domain={[0, 100]} />
                <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                <Legend wrapperStyle={{ fontSize: '11px', color: '#A3A3A3' }} />
                <Bar dataKey="Val mAP@50" fill="#D9A441" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Val mAP@50-95" fill="#00D68F" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </div>
  )
}

export function AlertsView({ alerts }) {
  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#000000] space-y-4">
      <div>
        <h2 className="text-lg font-bold text-[#FFFFFF]">Real-Time Detection &amp; Plate Alerts</h2>
        <p className="text-xs text-[#A3A3A3] mt-1">
          Events triggered automatically by real plate recognitions, low-confidence OCR flags, and traffic density.
        </p>
      </div>
      <div className="space-y-2.5">
        {(alerts || []).length === 0 ? (
          <div className="bg-[#101010] border border-[#292929] rounded-[12px] p-6 text-center text-xs text-[#A3A3A3]">
            No alerts recorded in the active session.
          </div>
        ) : (
          alerts.map((a) => (
            <div
              key={a.id}
              className="bg-[#151515] border border-[#292929] hover:bg-[#202020] hover:border-[#D9A441]/35 rounded-[10px] px-4 py-3 flex items-center justify-between gap-4 transition-colors duration-200"
            >
              <div className="flex items-center gap-3 min-w-0">
                <span
                  className={`p-2 rounded-[8px] shrink-0 ${
                    a.severity === 'warning'
                      ? 'bg-[#D9A441]/15 text-[#F0BD55]'
                      : a.severity === 'alert'
                        ? 'bg-[#EF4444]/15 text-[#EF4444]'
                        : 'bg-[#00D68F]/15 text-[#00D68F]'
                  }`}
                >
                  {a.severity === 'info' ? <CheckCircle2 className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
                </span>
                <div className="min-w-0">
                  <div className="text-sm font-semibold text-[#FFFFFF] truncate">{a.title}</div>
                  <div className="text-xs text-[#A3A3A3] truncate">{a.detail} • {a.source}</div>
                </div>
              </div>
              <span className="text-xs font-mono text-[#737373] shrink-0">{a.timestamp}</span>
            </div>
          ))
        )}
      </div>
    </div>
  )
}

export function RecordingsView({ recordings, videoJobs, onCancelJob, onRetryJob }) {
  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#000000] space-y-5">
      <div>
        <h2 className="text-lg font-bold text-[#FFFFFF]">Private Cloud Video Jobs &amp; Annotated Recordings</h2>
        <p className="text-xs text-[#A3A3A3] mt-1">
          Per-user asynchronous video processing jobs and signed private recordings (R2 / private vault).
        </p>
      </div>

      {videoJobs && videoJobs.length > 0 && (
        <div className="space-y-2">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-[#A3A3A3]">Background Processing Queue</h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {videoJobs.map((j) => (
              <div key={j.job_id} className="bg-[#101010] border border-[#292929] rounded-[10px] p-3.5 text-xs space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono font-semibold text-[#F0BD55]">{j.job_id}</span>
                  <span className={`font-mono text-[10.5px] uppercase px-2 py-0.5 rounded-full border ${
                    j.status === 'completed'
                      ? 'text-[#00D68F] border-[#00D68F]/40 bg-[#00D68F]/10'
                      : j.status === 'failed' || j.status === 'canceled'
                        ? 'text-[#EF4444] border-[#EF4444]/40 bg-[#EF4444]/10'
                        : 'text-[#F0BD55] border-[#D9A441]/40 bg-[#D9A441]/10'
                  }`}>
                    {j.status} ({j.progress_pct ?? 0}%)
                  </span>
                </div>
                <div className="w-full h-1.5 bg-[#151515] rounded-full overflow-hidden">
                  <div className="h-full bg-[#D9A441] transition-all" style={{ width: `${j.progress_pct ?? 0}%` }} />
                </div>
                <div className="text-[11px] text-[#A3A3A3] flex flex-wrap justify-between gap-1">
                  <span>{j.object_model} • {j.tracker_type} • {j.processed_frames}/{j.total_frames || '?'} frames</span>
                  {j.device_used && <span className="font-mono text-[#FFFFFF]">{j.device_used}</span>}
                </div>
                {j.error_message && <div className="text-[11px] text-[#EF4444]">{j.error_message}</div>}
                <div className="flex items-center gap-2 pt-1">
                  {(j.status === 'queued' || j.status === 'running') && (
                    <button
                      type="button"
                      onClick={() => onCancelJob?.(j.job_id)}
                      className="px-2.5 py-1 rounded bg-[#EF4444] text-white font-semibold"
                    >
                      Cancel
                    </button>
                  )}
                  {(j.status === 'failed' || j.status === 'canceled' || j.status === 'interrupted') && (
                    <button
                      type="button"
                      onClick={() => onRetryJob?.(j.job_id)}
                      className="px-2.5 py-1 rounded bg-[#D9A441] text-[#000000] font-semibold"
                    >
                      Retry
                    </button>
                  )}
                  {j.status === 'completed' && j.output_download_url && (
                    <a
                      href={apiUrl(j.output_download_url)}
                      download
                      className="inline-flex items-center gap-1 px-2.5 py-1 rounded bg-[#00D68F] text-[#000000] font-semibold"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Signed Download
                    </a>
                  )}
                </div>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {(recordings || []).map((r) => (
          <div
            key={r.media_id || r.filename}
            className="bg-[#151515] border border-[#292929] hover:border-[#D9A441]/45 rounded-[12px] p-4 flex flex-col justify-between gap-3 transition-colors duration-200"
          >
            <div className="flex items-start gap-3">
              <div className="p-2.5 rounded-[8px] bg-[#D9A441]/15 text-[#D9A441] shrink-0">
                <PlaySquare className="w-5 h-5" />
              </div>
              <div className="min-w-0">
                <div className="text-sm font-semibold text-[#FFFFFF] truncate">{r.filename}</div>
                <div className="text-xs text-[#A3A3A3] mt-0.5">{r.size_mb} MB • {r.modified}</div>
              </div>
            </div>
            <a
              href={apiUrl(r.download_url)}
              download
              className="inline-flex items-center justify-center gap-1.5 bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] text-xs font-semibold py-2 rounded-[8px] transition-colors duration-200"
            >
              <Download className="w-3.5 h-3.5" />
              Download Annotated Video
            </a>
          </div>
        ))}
      </div>
    </div>
  )
}

export function SearchGalleryView({ mode, detections, plates, ocrTelemetry, query, onQueryChange }) {
  const q = query.trim().toLowerCase()

  if (mode === 'plates') {
    const tel = ocrTelemetry || {}
    const filtered = (plates || []).filter(
      (p) =>
        !q ||
        (p.plate_text || '').toLowerCase().includes(q) ||
        (p.vehicle_class || '').toLowerCase().includes(q) ||
        String(p.vehicle_track_id ?? '').includes(q)
    )
    return (
      <div className="flex-1 overflow-y-auto p-5 bg-[#000000] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-[#FFFFFF]">Number Plate Search</h2>
            <p className="text-xs text-[#A3A3A3] mt-0.5">Filter recognized registration numbers, track IDs, and confidence scores.</p>
          </div>
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-[#D9A441] absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => onQueryChange(e.target.value)}
              placeholder="Filter plate (e.g. KL35)..."
              className="bg-[#151515] border border-[#292929] rounded-[8px] pl-8 pr-3 py-1.5 text-xs text-[#FFFFFF] placeholder-[#737373] focus:outline-none focus:border-[#D9A441]"
            />
          </div>
        </div>

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2.5 text-xs">
          <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-2.5">
            <div className="text-[10px] text-[#A3A3A3]">Detections / Attempts</div>
            <div className="font-mono font-semibold text-[#FFFFFF] mt-0.5">
              {tel.total_plate_detections ?? 0} / {tel.total_ocr_attempts ?? 0}
            </div>
          </div>
          <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-2.5">
            <div className="text-[10px] text-[#A3A3A3]">Unique Plates / Links</div>
            <div className="font-mono font-semibold text-[#FFFFFF] mt-0.5">
              {tel.unique_plates_processed ?? 0} / {tel.confirmed_vehicle_associations ?? 0}
            </div>
          </div>
          <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-2.5">
            <div className="text-[10px] text-[#A3A3A3]">Conf / Unc / Rej</div>
            <div className="font-mono font-semibold text-[#00D68F] mt-0.5">
              {tel.confirmed_reads ?? 0} / {tel.uncertain_reads ?? 0} / {tel.rejected_unreadable ?? 0}
            </div>
          </div>
          <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-2.5">
            <div className="text-[10px] text-[#A3A3A3]">Success Rate</div>
            <div className="font-mono font-semibold text-[#00D68F] mt-0.5">
              {tel.ocr_success_rate != null ? `${(tel.ocr_success_rate * 100).toFixed(1)}%` : 'Unavailable'}
            </div>
          </div>
          <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-2.5">
            <div className="text-[10px] text-[#A3A3A3]">Avg / P95 Latency</div>
            <div className="font-mono font-semibold text-[#F0BD55] mt-0.5">
              {tel.avg_ocr_ms != null ? `${tel.avg_ocr_ms}ms` : 'N/A'} / {tel.p95_ocr_ms != null ? `${tel.p95_ocr_ms}ms` : 'N/A'}
            </div>
          </div>
          <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-2.5">
            <div className="text-[10px] text-[#A3A3A3]">Cache Hits / Retries</div>
            <div className="font-mono font-semibold text-[#D9A441] mt-0.5">
              {tel.cached_ocr_hits ?? 0} / {tel.ocr_retries ?? 0}
            </div>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {filtered.map((p) => (
            <div
              key={p.id}
              className="bg-[#151515] border border-[#292929] hover:bg-[#202020] hover:border-[#D9A441]/45 rounded-[10px] p-3 flex items-center gap-3 transition-colors duration-200"
            >
              {p.thumbnail_b64 && (
                <img src={p.thumbnail_b64} alt={p.plate_text || p.status} className="w-24 h-12 rounded-[6px] object-contain bg-[#000000] border border-[#292929]" />
              )}
              <div className="min-w-0 flex-1">
                <div className="text-sm font-mono font-bold text-[#FFFFFF] flex items-center gap-2">
                  <CreditCard className="w-3.5 h-3.5 text-[#D9A441] shrink-0" />
                  <span>{p.plate_text || `[${p.status}]`}</span>
                </div>
                <div className="text-xs text-[#A3A3A3] mt-0.5">
                  {p.vehicle_track_id != null ? `Vehicle Track #${p.vehicle_track_id} (${p.vehicle_class})` : `Class: ${p.vehicle_class}`}
                </div>
                <div className="text-[11px] font-mono text-[#737373]">
                  OCR Conf: {(p.ocr_confidence * 100).toFixed(1)}% • {p.timestamp}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>
    )
  }

  const targetFilter =
    mode === 'people'
      ? (d) => (d.raw_class || d.class_name || '').toLowerCase() === 'person'
      : (d) =>
          Boolean(d.is_vehicle) ||
          [
            'bicycle',
            'car',
            'motorcycle',
            'bus',
            'truck',
            'hatchback',
            'sedan',
            'suv',
            'muv',
            'three-wheeler',
            'two-wheeler',
            'lcv',
            'mini-bus',
            'tempo-traveller',
            'van',
            'others',
          ].includes((d.raw_class || d.class_name || '').toLowerCase())
  const filtered = (detections || []).filter(
    (d) => targetFilter(d) && (!q || d.class_name.toLowerCase().includes(q) || String(d.track_id ?? '').includes(q))
  )

  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#000000] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-[#FFFFFF]">{mode === 'people' ? 'People Search' : 'Vehicle Search'}</h2>
          <p className="text-xs text-[#A3A3A3] mt-0.5">Real object crops, track IDs, and confidence values from active inference.</p>
        </div>
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-[#D9A441] absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            placeholder="Search class or track ID..."
            className="bg-[#151515] border border-[#292929] rounded-[8px] pl-8 pr-3 py-1.5 text-xs text-[#FFFFFF] placeholder-[#737373] focus:outline-none focus:border-[#D9A441]"
          />
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
        {filtered.map((d) => (
          <div
            key={d.id}
            className="bg-[#151515] border border-[#292929] hover:bg-[#202020] hover:border-[#D9A441]/45 rounded-[10px] p-3 flex items-center gap-3 transition-colors duration-200"
          >
            {d.thumbnail_b64 && (
              <img src={d.thumbnail_b64} alt={d.class_name} className="w-14 h-14 rounded-[8px] object-cover border border-[#292929] shrink-0" />
            )}
            <div className="min-w-0 flex-1">
              <div className="text-sm font-semibold text-[#FFFFFF]">
                {d.class_name}{' '}
                {d.track_id != null && <span className="text-[#F0BD55] font-mono text-xs">#{d.track_id}</span>}
              </div>
              <div className="text-xs text-[#A3A3A3] truncate">{d.source_name}</div>
              <div className="text-[11px] font-mono text-[#737373]">
                Conf: <span className="text-[#00D68F]">{(d.confidence * 100).toFixed(1)}%</span> • {d.time_only}
              </div>
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export function ReportsView({ reports, benchmarks }) {
  const plateTest =
    benchmarks?.plate_yolo26?.stress_and_test_evaluations?.untouched_iurs_test ||
    benchmarks?.plate_detector?.untouched_iurs_test_evaluation
  const dcTest =
    benchmarks?.plate_yolo26?.stress_and_test_evaluations?.external_datacluster_rgb ||
    benchmarks?.plate_detector?.external_datacluster_rgb_evaluation
  const ocrEnh =
    benchmarks?.ocr_phase5?.clean_benchmark?.fast_early_exit_balanced ||
    benchmarks?.ocr_tracking?.ocr_benchmark?.enhanced_ppocrv4_pipeline
  const bt = benchmarks?.ocr_tracking?.tracking_mot_benchmark?.results?.bytetrack

  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#000000] space-y-5">
      <div>
        <h2 className="text-lg font-bold text-[#FFFFFF]">Verified Evaluation &amp; Project Documentation Reports</h2>
        <p className="text-xs text-[#A3A3A3] mt-1">
          Human-readable HTML, Markdown (.md), and printable PDF reports in AI-VISION-SYSTEM/documentation/.
        </p>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-3">
          <div className="text-xs text-[#A3A3A3]">IURS Test mAP@50 / mAP@50-95</div>
          <div className="text-xl font-bold text-[#FFFFFF] mt-1 tabular-nums">
            {plateTest ? `${(plateTest.map50 * 100).toFixed(2)}% / ${(plateTest.map50_95 * 100).toFixed(1)}%` : '--'}
          </div>
        </div>
        <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-3">
          <div className="text-xs text-[#A3A3A3]">DataCluster RGB Precision / mAP@50</div>
          <div className="text-xl font-bold text-[#FFFFFF] mt-1 tabular-nums">
            {dcTest ? `${(dcTest.precision * 100).toFixed(1)}% / ${(dcTest.map50 * 100).toFixed(1)}%` : '--'}
          </div>
        </div>
        <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-3">
          <div className="text-xs text-[#A3A3A3]">OCR Exact / Char Acc</div>
          <div className="text-xl font-bold text-[#00D68F] mt-1 tabular-nums">
            {ocrEnh ? `${((ocrEnh.exact_accuracy ?? ocrEnh.exact_full_plate_accuracy) * 100).toFixed(1)}% / ${(ocrEnh.character_accuracy * 100).toFixed(1)}%` : '--'}
          </div>
        </div>
        <div className="bg-[#151515] border border-[#292929] rounded-[10px] p-3">
          <div className="text-xs text-[#A3A3A3]">ByteTrack IDF1</div>
          <div className="text-xl font-bold text-[#F0BD55] mt-1 tabular-nums">
            {bt ? `${(bt.idf1 * 100).toFixed(2)}%` : '--'}
          </div>
        </div>
      </div>

      {(() => {
        const grouped = Object.values(
          (reports || []).reduce((acc, rep) => {
            const stem = rep.stem || rep.filename.replace(/\.[^.]+$/, '')
            const fmt = (rep.format || rep.filename.split('.').pop() || '').toLowerCase()
            if (!acc[stem]) acc[stem] = { stem, title: stem.replaceAll('_', ' '), formats: {} }
            acc[stem].formats[fmt] = rep
            return acc
          }, {})
        )
        return (
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
            {grouped.map((doc) => {
              const primary = doc.formats.html || doc.formats.md || doc.formats.pdf
              return (
                <div
                  key={doc.stem}
                  className="bg-[#151515] border border-[#292929] hover:border-[#D9A441]/45 rounded-[10px] p-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3 transition-colors duration-200"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="p-2 rounded-[8px] bg-[#D9A441]/15 text-[#D9A441] shrink-0">
                      <FileText className="w-4 h-4" />
                    </div>
                    <div className="min-w-0">
                      <div className="text-sm font-medium text-[#FFFFFF] truncate">{doc.title}</div>
                      <div className="text-xs text-[#A3A3A3]">
                        Available: {Object.keys(doc.formats).map((f) => f.toUpperCase()).join(' / ')}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {primary && (
                      <a
                        href={apiUrl(primary.url)}
                        target="_blank"
                        rel="noreferrer"
                        className="px-3 py-1.5 rounded-[8px] bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] text-xs font-semibold transition-colors duration-200"
                      >
                        Read ({(primary.format || 'doc').toUpperCase()})
                      </a>
                    )}
                    {doc.formats.md && primary !== doc.formats.md && (
                      <a
                        href={apiUrl(doc.formats.md.url)}
                        target="_blank"
                        rel="noreferrer"
                        className="px-2.5 py-1.5 rounded-[8px] bg-[#202020] hover:bg-[#292929] text-[#FFFFFF] text-xs font-medium border border-[#292929]"
                      >
                        MD
                      </a>
                    )}
                    {doc.formats.pdf && primary !== doc.formats.pdf && (
                      <a
                        href={apiUrl(doc.formats.pdf.url)}
                        target="_blank"
                        rel="noreferrer"
                        className="px-2.5 py-1.5 rounded-[8px] bg-[#202020] hover:bg-[#292929] text-[#FFFFFF] text-xs font-medium border border-[#292929]"
                      >
                        PDF
                      </a>
                    )}
                  </div>
                </div>
              )
            })}
          </div>
        )
      })()}
    </div>
  )
}

export function SettingsView({
  settings,
  hardware,
  healthMeta,
  liveMetrics,
  onSaveSettings,
  onTestBackendConnection,
  backendStatus,
  backendError,
  backendLatencyMs,
  lastCheckedAt,
  hitlData,
  onVerifyHitl,
}) {
  const isBackendOnline = backendStatus === 'connected'
  const [form, setForm] = useState(
    settings || {
      processing_mode: 'balanced',
      object_model: 'auto',
      accel_backend: 'INTEL_GPU',
      tracker_type: 'bytetrack',
      obj_conf: 0.25,
      plate_conf: 0.25,
      ocr_min_conf: 0.45,
      ocr_interval: 6,
    }
  )
  const [backendUrl, setBackendUrl] = useState(() => getApiBaseUrl())
  const [savedMsg, setSavedMsg] = useState('')
  const [errorMsg, setErrorMsg] = useState('')
  const [connTesting, setConnTesting] = useState(false)
  const [connResult, setConnResult] = useState(null)
  const [editMap, setEditMap] = useState({})

  useEffect(() => {
    if (settings) {
      setForm(settings)
    }
  }, [settings])

  const handleTestConnection = async (targetUrl = backendUrl) => {
    if (!onTestBackendConnection) return
    setConnTesting(true)
    setConnResult(null)
    try {
      const cleaned = (targetUrl || '').trim()
      if (cleaned) setApiBaseUrl(cleaned)
      const res = await onTestBackendConnection(cleaned)
      setConnResult(res)
    } finally {
      setConnTesting(false)
    }
  }

  const handleSave = async (e) => {
    e.preventDefault()
    setErrorMsg('')
    setSavedMsg('')
    try {
      await onSaveSettings(form, backendUrl)
      setSavedMsg('Pipeline settings updated successfully.')
      setTimeout(() => setSavedMsg(''), 3000)
    } catch (err) {
      setErrorMsg(err?.message || 'Failed to update settings.')
    }
  }

  const pendingHitl = hitlData?.pending || []
  const verifiedHitl = hitlData?.verified || []
  const gate = hitlData?.promotion_gate || {}

  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#000000] space-y-5">
      <form onSubmit={handleSave} className="max-w-2xl bg-[#101010] border border-[#292929] rounded-[12px] p-5 space-y-4">
        <div className="flex items-center gap-2">
          <Sliders className="w-4 h-4 text-[#D9A441]" />
          <h2 className="text-base font-bold text-[#FFFFFF]">Inference &amp; Tracking Pipeline Settings</h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
          <label className="block">
            <span className="text-[#A3A3A3] font-medium">Processing Mode Preset</span>
            <select
              value={form.processing_mode || 'balanced'}
              onChange={(e) => setForm({ ...form, processing_mode: e.target.value })}
              className="mt-1.5 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 text-[#FFFFFF]"
            >
              <option value="accuracy">Accuracy (YOLO26s + Dual-Pass OCR)</option>
              <option value="balanced">Balanced (YOLO26n 640 + Fast OCR)</option>
              <option value="realtime">Real-Time (YOLO26n 416 + YOLO26n ANPR)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-[#A3A3A3] font-medium">Object Detection Model</span>
            <select
              value={form.object_model || 'auto'}
              onChange={(e) => setForm({ ...form, object_model: e.target.value })}
              className="mt-1.5 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 text-[#FFFFFF]"
            >
              <option value="auto">YOLO26n (Existing)</option>
              <option value="uvh26">UVH-26 YOLOv11-S</option>
              <option value="uvh26_dual">Dual Detector (UVH-26 + YOLO26n)</option>
              <optgroup label="Legacy / Explicit Weight Overrides">
                <option value="yolo26n_ov">YOLO26n OpenVINO 416px (Fastest CPU)</option>
                <option value="yolo26n_ov640">YOLO26n OpenVINO 640px (Balanced)</option>
                <option value="yolo26n">YOLO26n PyTorch</option>
                <option value="yolo26s">YOLO26s PyTorch</option>
                <option value="yolo26m">YOLO26m PyTorch</option>
                <option value="yolo11n">YOLO11n (Legacy Baseline)</option>
                <option value="yolo11s">YOLO11s (Legacy Baseline)</option>
              </optgroup>
            </select>
          </label>

          <label className="block">
            <span className="text-[#A3A3A3] font-medium">Accelerator Backend</span>
            <select
              value={form.accel_backend || 'INTEL_GPU'}
              onChange={(e) => setForm({ ...form, accel_backend: e.target.value })}
              className="mt-1.5 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 text-[#FFFFFF]"
            >
              <option value="CUDA">CUDA (Cloud NVIDIA GPU — PyTorch &amp; ONNX Runtime CUDA)</option>
              <option value="INTEL_GPU">INTEL_GPU (Default — Validated OpenVINO iGPU)</option>
              <option value="AUTO">AUTO (NVIDIA CUDA / Intel GPU with explicit CPU fallback)</option>
              <option value="CPU">CPU (Explicit CPU — PyTorch &amp; OpenVINO CPU)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-[#A3A3A3] font-medium">Multi-Object Tracker</span>
            <select
              value={form.tracker_type}
              onChange={(e) => setForm({ ...form, tracker_type: e.target.value })}
              className="mt-1.5 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-2 text-[#FFFFFF]"
            >
              <option value="bytetrack">ByteTrack</option>
              <option value="botsort">BoT-SORT</option>
            </select>
          </label>

          <label className="block">
            <span className="text-[#A3A3A3] font-medium">Object Confidence: {form.obj_conf}</span>
            <input
              type="range"
              min="0.1"
              max="0.85"
              step="0.05"
              value={form.obj_conf}
              onChange={(e) => setForm({ ...form, obj_conf: parseFloat(e.target.value) })}
              className="mt-2 w-full accent-[#D9A441]"
            />
          </label>

          <label className="block">
            <span className="text-[#A3A3A3] font-medium">Plate Confidence: {form.plate_conf}</span>
            <input
              type="range"
              min="0.1"
              max="0.85"
              step="0.05"
              value={form.plate_conf}
              onChange={(e) => setForm({ ...form, plate_conf: parseFloat(e.target.value) })}
              className="mt-2 w-full accent-[#D9A441]"
            />
          </label>

          <label className="block">
            <span className="text-[#A3A3A3] font-medium">OCR Min Confidence: {form.ocr_min_conf}</span>
            <input
              type="range"
              min="0.2"
              max="0.9"
              step="0.05"
              value={form.ocr_min_conf}
              onChange={(e) => setForm({ ...form, ocr_min_conf: parseFloat(e.target.value) })}
              className="mt-2 w-full accent-[#D9A441]"
            />
          </label>

          <label className="block">
            <span className="text-[#A3A3A3] font-medium">OCR Cache Interval (frames)</span>
            <input
              type="number"
              min="1"
              max="30"
              value={form.ocr_interval}
              onChange={(e) => setForm({ ...form, ocr_interval: parseInt(e.target.value || '6', 10) })}
              className="mt-1.5 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-1.5 text-[#FFFFFF]"
            />
          </label>

          <div className="block sm:col-span-2 space-y-2">
            <label className="block">
              <span className="text-[#A3A3A3] font-medium">
                Local Engine / Backend URL (Loopback http://127.0.0.1:&lt;port&gt;)
              </span>
              <input
                type="url"
                value={backendUrl}
                onChange={(e) => setBackendUrl(e.target.value)}
                placeholder="http://127.0.0.1:8080"
                className="mt-1.5 w-full bg-[#151515] border border-[#292929] focus:border-[#D9A441] rounded-[8px] px-3 py-1.5 text-[#FFFFFF] placeholder-[#737373]"
              />
            </label>
            <div className="flex flex-wrap items-center gap-2 text-[11px]">
              <button
                type="button"
                disabled={connTesting}
                onClick={() => handleTestConnection(backendUrl)}
                className="px-2.5 py-1 rounded-[6px] bg-[#151515] hover:bg-[#202020] border border-[#D9A441]/50 text-[#F0BD55] font-medium transition-colors duration-200 disabled:opacity-50"
              >
                {connTesting ? 'Testing...' : 'Test Local Connection'}
              </button>
              {connResult ? (
                <span className={connResult.ok ? 'text-[#00D68F] font-mono' : 'text-[#EF4444]'}>
                  {connResult.ok
                    ? `Connected: ${connResult.data?.hardware?.active_backend || 'OK'} (${connResult.data?.hardware?.device_name || 'Local'})`
                    : connResult.error}
                </span>
              ) : (
                <span
                  className={
                    backendStatus === 'connected'
                      ? 'text-[#00D68F]'
                      : backendStatus === 'disconnected'
                        ? 'text-[#EF4444]'
                        : 'text-[#A3A3A3]'
                  }
                >
                  {backendStatus === 'connected'
                    ? 'Local Engine connected'
                    : backendStatus === 'disconnected'
                      ? backendError || 'Local Engine offline'
                      : 'Checking Local Engine...'}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="bg-[#080808] border border-[#292929] rounded-[10px] p-3 text-[11px] space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[#FFFFFF] font-semibold">Actual Active Hardware Status</span>
            <span className={isBackendOnline ? 'font-mono text-[#00D68F]' : 'font-mono text-[#EF4444]'}>
              {isBackendOnline
                ? `Backend: ${hardware?.active_backend || 'Pending Verification'} (Requested: ${hardware?.requested_backend || 'AUTO'})`
                : 'Backend: Disconnected (Offline)'}
            </span>
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-[10.5px] text-[#737373] font-mono border-b border-[#292929]/70 pb-1.5">
            <span>API: {getDisplayApiBaseUrl()}</span>
            <span>Deploy: {healthMeta?.deploy_mode || 'cloud'}</span>
            <span>DB: {healthMeta?.database_backend || '--'}</span>
            <span>Storage: {healthMeta?.storage_backend || '--'}</span>
            <span>Health RTT: {backendLatencyMs != null ? `${backendLatencyMs}ms` : '--'}</span>
            <span>Last Check: {lastCheckedAt || '--'}</span>
          </div>
          {isBackendOnline ? (
            <>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-1.5 pt-1 text-[#A3A3A3]">
                <div>
                  Active Model: <span className="text-[#F0BD55] font-semibold">{hardware?.active_model || 'YOLO26n (Existing)'}</span>
                </div>
                <div>
                  Architecture: <span className="text-[#FFFFFF] font-mono">{hardware?.model_architecture || 'YOLO26n'}</span>
                </div>
                <div>
                  Status:{' '}
                  <span className={hardware?.fallback_used ? 'text-[#F59E0B] font-mono' : 'text-[#00D68F] font-mono'}>
                    {hardware?.model_loading_status || 'Loaded • Verified'}
                  </span>
                </div>
                <div>
                  Latency / Det FPS:{' '}
                  <span className="text-[#FFFFFF] font-mono">
                    {liveMetrics?.objDetMs ?? liveMetrics?.latencyMs ?? '--'}ms /{' '}
                    {liveMetrics?.objDetMs > 0
                      ? `${(1000 / liveMetrics.objDetMs).toFixed(1)} FPS`
                      : liveMetrics?.fps > 0
                        ? `${liveMetrics.fps.toFixed(1)} FPS`
                        : '--'}
                  </span>
                </div>
              </div>
              <div className="text-[#A3A3A3]">
                Object: <span className="text-[#FFFFFF] font-mono">{hardware?.object_detector_device || 'PyTorch CPU'}</span> • Plate:{' '}
                <span className="text-[#FFFFFF] font-mono">{hardware?.plate_detector_device || 'PyTorch CPU'}</span> • OCR:{' '}
                <span className="text-[#FFFFFF] font-mono">{hardware?.ocr_device || 'CPU'}</span>
              </div>
              {hardware?.intel_gpu_available && (
                <div className="text-[#A3A3A3]">
                  Detected iGPU: <span className="text-[#FFFFFF]">{hardware.intel_gpu_name}</span> (OpenVINO {hardware.openvino_version})
                </div>
              )}
              {hardware?.fallback_used && hardware?.fallback_reason && (
                <div className="text-[#F59E0B]">Fallback Notice: {hardware.fallback_reason}</div>
              )}
            </>
          ) : (
            <div className="pt-1 text-[#EF4444]">
              Local inference hardware unavailable because no FastAPI backend is connected. GPU is not active.
            </div>
          )}
        </div>

        <div className="flex items-center gap-3 pt-2">
          <button
            type="submit"
            className="inline-flex items-center gap-1.5 bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] text-xs font-semibold px-4 py-2 rounded-[8px] transition-colors duration-200"
          >
            <Save className="w-3.5 h-3.5" />
            Save &amp; Apply Settings
          </button>
          {savedMsg && <span className="text-xs text-[#00D68F]">{savedMsg}</span>}
          {errorMsg && <span className="text-xs text-[#EF4444]">{errorMsg}</span>}
        </div>
      </form>

      {/* Visitor-Owned Local Architecture & Privacy Summary */}
      <div className="max-w-2xl bg-[#101010] border border-[#292929] rounded-[12px] p-5 space-y-2.5 text-xs">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#FFFFFF]">Visitor-Owned Local GPU Architecture &amp; Privacy</h3>
          <span className="text-[10.5px] font-mono bg-[#D9A441]/15 text-[#F0BD55] border border-[#D9A441]/35 px-2 py-0.5 rounded-[6px]">
            100% Local Inference • 127.0.0.1
          </span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] text-[#A3A3A3]">
          <div>
            Database Backend: <span className="text-[#FFFFFF] font-mono">{healthMeta?.database_backend || 'sqlite'}</span>
          </div>
          <div>
            Media Storage: <span className="text-[#FFFFFF] font-mono">{healthMeta?.storage_backend || 'local_signed_vault'}</span>
          </div>
          <div>
            Auth / Pairing: <span className="text-[#FFFFFF] font-mono">{healthMeta?.pairing_enabled ? 'Local Pairing JWT' : healthMeta?.auth_required ? 'JWT Required' : 'Local Dev Mode'}</span>
          </div>
          <div>
            CORS Policy: <span className="text-[#FFFFFF] font-mono">{healthMeta?.cors_policy || 'restricted'}</span>
          </div>
        </div>
      </div>

      {/* Controlled Human-in-the-Loop (HITL) Dataset Curation */}
      <div className="max-w-2xl bg-[#101010] border border-[#292929] rounded-[12px] p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-[#FFFFFF]">Controlled Continuous Learning (HITL Curation Queue)</h3>
            <p className="text-[11px] text-[#A3A3A3] mt-0.5">
              {gate.policy || 'Zero silent weight mutation: flagged detections require human verification before entering hitl_curated/v1.'}
            </p>
          </div>
          <span className="text-[11px] font-mono bg-[#D9A441]/15 text-[#F0BD55] border border-[#D9A441]/35 px-2.5 py-1 rounded-[8px]">
            v1 Verified: {verifiedHitl.length} / {gate.recommended_min_samples ?? 25} • Gate: {gate.baseline_val_map50_95 ?? 0.6175}
          </span>
        </div>

        {pendingHitl.length === 0 ? (
          <div className="bg-[#080808] border border-[#292929] rounded-[10px] p-3 text-xs text-[#A3A3A3]">
            No pending samples flagged yet. Use the Flag icon on any Live Detection or click a Plate card to queue samples for human review.
          </div>
        ) : (
          <div className="space-y-2.5">
            {pendingHitl.map((item) => {
              const curEdit = editMap[item.sample_id] || {
                cls: item.suggested_label || 'number_plate',
                plate: item.ocr_text || '',
              }
              return (
                <div
                  key={item.sample_id}
                  className="bg-[#151515] border border-[#292929] rounded-[10px] p-3 flex flex-col sm:flex-row items-start sm:items-center gap-3"
                >
                  {item.thumbnail_b64 && (
                    <img src={item.thumbnail_b64} alt={item.sample_id} className="w-20 h-14 object-contain bg-[#000000] rounded-[6px] border border-[#292929] shrink-0" />
                  )}
                  <div className="flex-1 min-w-0 grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs w-full">
                    <input
                      type="text"
                      value={curEdit.cls}
                      onChange={(e) => setEditMap({ ...editMap, [item.sample_id]: { ...curEdit, cls: e.target.value } })}
                      placeholder="Class label"
                      className="bg-[#080808] border border-[#292929] focus:border-[#D9A441] rounded-[6px] px-2 py-1 text-[#FFFFFF]"
                    />
                    <input
                      type="text"
                      value={curEdit.plate}
                      onChange={(e) => setEditMap({ ...editMap, [item.sample_id]: { ...curEdit, plate: e.target.value.toUpperCase() } })}
                      placeholder="Corrected plate text"
                      className="bg-[#080808] border border-[#292929] focus:border-[#D9A441] rounded-[6px] px-2 py-1 font-mono text-[#FFFFFF]"
                    />
                    <div className="sm:col-span-2 text-[10.5px] text-[#A3A3A3]">
                      {item.source_name} • {item.created_at} {item.notes ? `• ${item.notes}` : ''}
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      onClick={() =>
                        onVerifyHitl?.({
                          sample_id: item.sample_id,
                          action: 'approve',
                          corrected_class: curEdit.cls,
                          corrected_plate_text: curEdit.plate,
                        })
                      }
                      className="inline-flex items-center gap-1 bg-[#00D68F] hover:bg-emerald-400 text-[#000000] text-xs font-semibold px-2.5 py-1.5 rounded-[6px] transition-colors duration-200"
                    >
                      <Check className="w-3.5 h-3.5" />
                      Verify
                    </button>
                    <button
                      type="button"
                      onClick={() => onVerifyHitl?.({ sample_id: item.sample_id, action: 'reject' })}
                      className="inline-flex items-center gap-1 bg-[#EF4444]/85 hover:bg-[#EF4444] text-white text-xs font-semibold px-2.5 py-1.5 rounded-[6px] transition-colors duration-200"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                      Reject
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </div>
    </div>
  )
}
