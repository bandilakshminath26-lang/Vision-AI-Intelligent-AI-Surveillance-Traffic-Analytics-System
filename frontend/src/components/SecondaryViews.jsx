import React, { useEffect, useState } from 'react'
import { apiUrl, getApiBaseUrl } from '../config'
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
    <div className="flex-1 overflow-y-auto p-5 bg-[#080D17] space-y-5">
      <div>
        <h2 className="text-lg font-bold text-white">Connected Input Pipelines</h2>
        <p className="text-xs text-slate-400 mt-1">
          Hardware: {state?.hardware?.device_name || 'CPU Local Execution'} ({state?.hardware?.active_backend || 'CPU'}) • Object Model:{' '}
          {state?.settings?.object_model} • Tracker: {state?.settings?.tracker_type}
        </p>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {items.map((it) => {
          const Icon = it.icon
          const p = previews[it.mode] || {}
          return (
            <div key={it.mode} className="bg-[#10192A] border border-[#1B2A42] rounded-lg overflow-hidden flex flex-col">
              <div className="h-44 bg-[#060A12] flex items-center justify-center relative">
                {p.preview_b64 ? (
                  <img src={p.preview_b64} alt={it.title} className="w-full h-full object-cover" />
                ) : (
                  <Icon className="w-10 h-10 text-slate-500" />
                )}
                <span className="absolute top-2.5 right-2.5 text-[10px] font-semibold uppercase px-2 py-0.5 rounded-full bg-black/70 text-slate-200 border border-slate-700">
                  {p.status || 'idle'}
                </span>
              </div>
              <div className="p-4 flex-1 flex flex-col justify-between gap-3">
                <div>
                  <h3 className="text-sm font-semibold text-white">{it.title}</h3>
                  <p className="text-xs text-slate-400 mt-1">{it.desc}</p>
                </div>
                <button
                  type="button"
                  onClick={() => onJumpLive(it.mode)}
                  className="w-full bg-[#1D6CF2] hover:bg-blue-500 text-white text-xs font-medium py-2 rounded-md transition-colors"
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
    <div className="flex-1 overflow-y-auto p-5 bg-[#080D17] space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-lg font-bold text-white">Real-Time Session &amp; Model Benchmark Analytics</h2>
          <p className="text-xs text-slate-400 mt-1">
            Live stage latency telemetry paired with YOLO11/YOLO26 COCO 2017, IURS plate detection, and PP-OCRv4 benchmarks.
          </p>
        </div>
        <a
          href={apiUrl('/api/export/csv')}
          download="visionguard_detections.csv"
          className="inline-flex items-center gap-1.5 bg-[#10192A] hover:bg-[#162238] border border-emerald-500/40 text-emerald-300 text-xs font-medium px-3 py-1.5 rounded-md"
        >
          <Download className="w-3.5 h-3.5" />
          Export Session CSV
        </a>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
        {/* Chart 1: Live Session Detections Timeline */}
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-4">
          <h3 className="text-sm font-semibold text-white mb-3">Live Session Class Counts per Analyzed Frame</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="time" stroke="#94A3B8" fontSize={11} />
                <YAxis stroke="#94A3B8" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', fontSize: '12px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line type="monotone" dataKey="people" name="People" stroke="#22C55E" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="vehicles" name="Vehicles" stroke="#3B82F6" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="buses" name="Buses" stroke="#EF4444" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="plates" name="Plates" stroke="#06B6D4" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 2: Per-Stage Inference Latency Breakdown & FPS */}
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-4">
          <h3 className="text-sm font-semibold text-white mb-3">Per-Stage Pipeline Latency (ms) &amp; FPS</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={history}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="time" stroke="#94A3B8" fontSize={11} />
                <YAxis yAxisId="left" stroke="#94A3B8" fontSize={11} />
                <YAxis yAxisId="right" orientation="right" stroke="#10B981" fontSize={11} />
                <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', fontSize: '12px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Line yAxisId="left" type="monotone" dataKey="obj_det_ms" name="ObjDet (ms)" stroke="#38BDF8" strokeWidth={2} dot={false} />
                <Line yAxisId="left" type="monotone" dataKey="plate_det_ms" name="PlateDet (ms)" stroke="#A855F7" strokeWidth={2} dot={false} />
                <Line yAxisId="left" type="monotone" dataKey="ocr_ms" name="OCR (ms)" stroke="#F59E0B" strokeWidth={2} dot={false} />
                <Line yAxisId="right" type="monotone" dataKey="fps" name="FPS" stroke="#10B981" strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 3: Live Confidence Distribution & Plate Recognition Status */}
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-4">
          <h3 className="text-sm font-semibold text-white mb-3">Confidence Bands &amp; Plate Recognition Status</h3>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-3 h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={confDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="band" stroke="#94A3B8" fontSize={10} />
                <YAxis stroke="#94A3B8" fontSize={11} allowDecimals={false} />
                <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', fontSize: '12px' }} />
                <Legend wrapperStyle={{ fontSize: '10px' }} />
                <Bar dataKey="Objects" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Plates" fill="#10B981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={plateStatusDist}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="status" stroke="#94A3B8" fontSize={10} />
                <YAxis stroke="#94A3B8" fontSize={11} allowDecimals={false} />
                <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', fontSize: '12px' }} />
                <Bar dataKey="count" name="Plate Records" fill="#F59E0B" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 4: COCO 2017 YOLO11 vs YOLO26 + Custom Plate Ablation */}
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-4">
          <h3 className="text-sm font-semibold text-white mb-3">YOLO11 vs YOLO26 COCO Accuracy (%)</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={cocoModels}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="name" stroke="#94A3B8" fontSize={10} />
                <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 100]} />
                <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', fontSize: '12px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="mAP50" fill="#3B82F6" radius={[4, 4, 0, 0]} />
                <Bar dataKey="mAP50_95" fill="#06B6D4" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Precision" fill="#10B981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Chart 5: Custom Plate Detector Ablation (exp1..exp6) */}
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-4 xl:col-span-2">
          <h3 className="text-sm font-semibold text-white mb-3">Custom Indian Number Plate Detector Ablation (exp1 – exp6)</h3>
          <div className="h-60">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={plateExps}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1E293B" />
                <XAxis dataKey="name" stroke="#94A3B8" fontSize={10} />
                <YAxis stroke="#94A3B8" fontSize={11} domain={[0, 100]} />
                <Tooltip contentStyle={{ backgroundColor: '#0F172A', borderColor: '#334155', fontSize: '12px' }} />
                <Legend wrapperStyle={{ fontSize: '11px' }} />
                <Bar dataKey="Val mAP@50" fill="#2563EB" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Val mAP@50-95" fill="#10B981" radius={[4, 4, 0, 0]} />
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
    <div className="flex-1 overflow-y-auto p-5 bg-[#080D17] space-y-4">
      <div>
        <h2 className="text-lg font-bold text-white">Real-Time Detection &amp; Plate Alerts</h2>
        <p className="text-xs text-slate-400 mt-1">
          Events triggered automatically by real plate recognitions, low-confidence OCR flags, and traffic density.
        </p>
      </div>
      <div className="space-y-2.5">
        {(alerts || []).length === 0 ? (
          <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-6 text-center text-xs text-slate-400">
            No alerts recorded in the active session.
          </div>
        ) : (
          alerts.map((a) => (
            <div
              key={a.id}
              className="bg-[#10192A] border border-[#1B2A42] rounded-lg px-4 py-3 flex items-center justify-between gap-4"
            >
              <div className="flex items-center gap-3 min-w-0">
                <span
                  className={`p-2 rounded-lg shrink-0 ${
                    a.severity === 'warning'
                      ? 'bg-amber-500/15 text-amber-400'
                      : a.severity === 'alert'
                        ? 'bg-red-500/15 text-red-400'
                        : 'bg-emerald-500/15 text-emerald-400'
                  }`}
                >
                  {a.severity === 'info' ? <CheckCircle2 className="w-4 h-4" /> : <AlertTriangle className="w-4 h-4" />}
                </span>
                <div className="min-w-0">
                  <div className="text-sm font-semibold text-white truncate">{a.title}</div>
                  <div className="text-xs text-slate-400 truncate">{a.detail} • {a.source}</div>
                </div>
              </div>
              <span className="text-xs font-mono text-slate-400 shrink-0">{a.timestamp}</span>
            </div>
          ))
        )}
      </div>
    </div>
  )
}

export function RecordingsView({ recordings }) {
  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#080D17] space-y-4">
      <div>
        <h2 className="text-lg font-bold text-white">Annotated Video Recordings</h2>
        <p className="text-xs text-slate-400 mt-1">
          Exported MP4 videos with bounding boxes, ByteTrack/BoT-SORT IDs, and recognized license plates from results/videos/.
        </p>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-4">
        {(recordings || []).map((r) => (
          <div key={r.filename} className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-4 flex flex-col justify-between gap-3">
            <div className="flex items-start gap-3">
              <div className="p-2.5 rounded-lg bg-blue-500/15 text-blue-400 shrink-0">
                <PlaySquare className="w-5 h-5" />
              </div>
              <div className="min-w-0">
                <div className="text-sm font-semibold text-white truncate">{r.filename}</div>
                <div className="text-xs text-slate-400 mt-0.5">{r.size_mb} MB • {r.modified}</div>
              </div>
            </div>
            <a
              href={apiUrl(r.download_url)}
              download
              className="inline-flex items-center justify-center gap-1.5 bg-[#1D6CF2] hover:bg-blue-500 text-white text-xs font-medium py-2 rounded-md transition-colors"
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

export function SearchGalleryView({ mode, detections, plates, query, onQueryChange }) {
  const q = query.trim().toLowerCase()

  if (mode === 'plates') {
    const filtered = (plates || []).filter(
      (p) =>
        !q ||
        (p.plate_text || '').toLowerCase().includes(q) ||
        (p.vehicle_class || '').toLowerCase().includes(q) ||
        String(p.vehicle_track_id ?? '').includes(q)
    )
    return (
      <div className="flex-1 overflow-y-auto p-5 bg-[#080D17] space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-lg font-bold text-white">Number Plate Search</h2>
            <p className="text-xs text-slate-400 mt-0.5">Filter recognized registration numbers, track IDs, and confidence scores.</p>
          </div>
          <div className="relative">
            <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => onQueryChange(e.target.value)}
              placeholder="Filter plate (e.g. KL35)..."
              className="bg-[#10192A] border border-[#1E2C45] rounded-md pl-8 pr-3 py-1.5 text-xs text-white focus:outline-none focus:border-blue-500"
            />
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
          {filtered.map((p) => (
            <div key={p.id} className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3 flex items-center gap-3">
              {p.thumbnail_b64 && (
                <img src={p.thumbnail_b64} alt={p.plate_text || p.status} className="w-24 h-12 rounded object-contain bg-black border border-slate-700" />
              )}
              <div className="min-w-0 flex-1">
                <div className="text-sm font-mono font-bold text-white flex items-center gap-2">
                  <CreditCard className="w-3.5 h-3.5 text-blue-400 shrink-0" />
                  <span>{p.plate_text || `[${p.status}]`}</span>
                </div>
                <div className="text-xs text-slate-400 mt-0.5">
                  {p.vehicle_track_id != null ? `Vehicle Track #${p.vehicle_track_id} (${p.vehicle_class})` : `Class: ${p.vehicle_class}`}
                </div>
                <div className="text-[11px] font-mono text-slate-500">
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
      ? (d) => d.class_id === 0
      : (d) => [1, 2, 3, 5, 7].includes(d.class_id)
  const filtered = (detections || []).filter(
    (d) => targetFilter(d) && (!q || d.class_name.toLowerCase().includes(q) || String(d.track_id ?? '').includes(q))
  )

  return (
    <div className="flex-1 overflow-y-auto p-5 bg-[#080D17] space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-lg font-bold text-white">{mode === 'people' ? 'People Search' : 'Vehicle Search'}</h2>
          <p className="text-xs text-slate-400 mt-0.5">Real object crops, track IDs, and confidence values from active inference.</p>
        </div>
        <div className="relative">
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            placeholder="Search class or track ID..."
            className="bg-[#10192A] border border-[#1E2C45] rounded-md pl-8 pr-3 py-1.5 text-xs text-white focus:outline-none focus:border-blue-500"
          />
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-4 gap-3">
        {filtered.map((d) => (
          <div key={d.id} className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3 flex items-center gap-3">
            {d.thumbnail_b64 && (
              <img src={d.thumbnail_b64} alt={d.class_name} className="w-14 h-14 rounded object-cover border border-slate-700 shrink-0" />
            )}
            <div className="min-w-0 flex-1">
              <div className="text-sm font-semibold text-white">
                {d.class_name} {d.track_id != null ? `#${d.track_id}` : ''}
              </div>
              <div className="text-xs text-slate-400 truncate">{d.source_name}</div>
              <div className="text-[11px] font-mono text-slate-500">
                Conf: {(d.confidence * 100).toFixed(1)}% • {d.time_only}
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
    <div className="flex-1 overflow-y-auto p-5 bg-[#080D17] space-y-5">
      <div>
        <h2 className="text-lg font-bold text-white">Verified Evaluation &amp; Project Documentation Reports</h2>
        <p className="text-xs text-slate-400 mt-1">
          Human-readable HTML, Markdown (.md), and printable PDF reports in AI-VISION-SYSTEM/documentation/.
        </p>
      </div>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-3">
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3">
          <div className="text-xs text-slate-400">IURS Test mAP@50 / mAP@50-95</div>
          <div className="text-xl font-bold text-white mt-1">
            {plateTest ? `${(plateTest.map50 * 100).toFixed(2)}% / ${(plateTest.map50_95 * 100).toFixed(1)}%` : '--'}
          </div>
        </div>
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3">
          <div className="text-xs text-slate-400">DataCluster RGB Precision / mAP@50</div>
          <div className="text-xl font-bold text-white mt-1">
            {dcTest ? `${(dcTest.precision * 100).toFixed(1)}% / ${(dcTest.map50 * 100).toFixed(1)}%` : '--'}
          </div>
        </div>
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3">
          <div className="text-xs text-slate-400">OCR Exact / Char Acc</div>
          <div className="text-xl font-bold text-white mt-1">
            {ocrEnh ? `${((ocrEnh.exact_accuracy ?? ocrEnh.exact_full_plate_accuracy) * 100).toFixed(1)}% / ${(ocrEnh.character_accuracy * 100).toFixed(1)}%` : '--'}
          </div>
        </div>
        <div className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3">
          <div className="text-xs text-slate-400">ByteTrack IDF1</div>
          <div className="text-xl font-bold text-white mt-1">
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
                <div key={doc.stem} className="bg-[#10192A] border border-[#1B2A42] rounded-lg p-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="p-2 rounded bg-blue-500/15 text-blue-400 shrink-0">
                      <FileText className="w-4 h-4" />
                    </div>
                    <div className="min-w-0">
                      <div className="text-sm font-medium text-white truncate">{doc.title}</div>
                      <div className="text-xs text-slate-400">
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
                        className="px-3 py-1.5 rounded-md bg-[#1D6CF2] hover:bg-blue-500 text-white text-xs font-medium"
                      >
                        Read ({(primary.format || 'doc').toUpperCase()})
                      </a>
                    )}
                    {doc.formats.md && primary !== doc.formats.md && (
                      <a
                        href={apiUrl(doc.formats.md.url)}
                        target="_blank"
                        rel="noreferrer"
                        className="px-2.5 py-1.5 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700"
                      >
                        MD
                      </a>
                    )}
                    {doc.formats.pdf && primary !== doc.formats.pdf && (
                      <a
                        href={apiUrl(doc.formats.pdf.url)}
                        target="_blank"
                        rel="noreferrer"
                        className="px-2.5 py-1.5 rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-medium border border-slate-700"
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

export function SettingsView({ settings, hardware, onSaveSettings, hitlData, onVerifyHitl }) {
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
  const [editMap, setEditMap] = useState({})

  useEffect(() => {
    if (settings) {
      setForm(settings)
    }
  }, [settings])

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
    <div className="flex-1 overflow-y-auto p-5 bg-[#080D17] space-y-5">
      <form onSubmit={handleSave} className="max-w-2xl bg-[#10192A] border border-[#1B2A42] rounded-lg p-5 space-y-4">
        <div className="flex items-center gap-2">
          <Sliders className="w-4 h-4 text-blue-400" />
          <h2 className="text-base font-bold text-white">Inference &amp; Tracking Pipeline Settings</h2>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs">
          <label className="block">
            <span className="text-slate-300 font-medium">Processing Mode Preset</span>
            <select
              value={form.processing_mode || 'balanced'}
              onChange={(e) => setForm({ ...form, processing_mode: e.target.value, object_model: 'auto' })}
              className="mt-1.5 w-full bg-[#0A111E] border border-[#22324D] rounded-md px-3 py-2 text-white"
            >
              <option value="accuracy">Accuracy (YOLO26s + Dual-Pass OCR)</option>
              <option value="balanced">Balanced (YOLO26n 640 + Fast OCR)</option>
              <option value="realtime">Real-Time (YOLO26n 416 + YOLO26n ANPR)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-slate-300 font-medium">General Object Detector Override</span>
            <select
              value={form.object_model || 'auto'}
              onChange={(e) => setForm({ ...form, object_model: e.target.value })}
              className="mt-1.5 w-full bg-[#0A111E] border border-[#22324D] rounded-md px-3 py-2 text-white"
            >
              <option value="auto">Auto (Use Processing Mode Preset)</option>
              <option value="yolo26n_ov">YOLO26n OpenVINO 416px (Fastest CPU)</option>
              <option value="yolo26n_ov640">YOLO26n OpenVINO 640px (Balanced)</option>
              <option value="yolo26n">YOLO26n PyTorch</option>
              <option value="yolo26s">YOLO26s PyTorch</option>
              <option value="yolo26m">YOLO26m PyTorch</option>
              <option value="yolo11n">YOLO11n (Legacy Baseline)</option>
              <option value="yolo11s">YOLO11s (Legacy Baseline)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-slate-300 font-medium">Accelerator Backend</span>
            <select
              value={form.accel_backend || 'INTEL_GPU'}
              onChange={(e) => setForm({ ...form, accel_backend: e.target.value })}
              className="mt-1.5 w-full bg-[#0A111E] border border-[#22324D] rounded-md px-3 py-2 text-white"
            >
              <option value="INTEL_GPU">INTEL_GPU (Default — Validated OpenVINO iGPU)</option>
              <option value="AUTO">AUTO (Intel GPU if compatible, explicit CPU fallback)</option>
              <option value="CPU">CPU (Explicit CPU — PyTorch &amp; OpenVINO CPU)</option>
            </select>
          </label>

          <label className="block">
            <span className="text-slate-300 font-medium">Multi-Object Tracker</span>
            <select
              value={form.tracker_type}
              onChange={(e) => setForm({ ...form, tracker_type: e.target.value })}
              className="mt-1.5 w-full bg-[#0A111E] border border-[#22324D] rounded-md px-3 py-2 text-white"
            >
              <option value="bytetrack">ByteTrack</option>
              <option value="botsort">BoT-SORT</option>
            </select>
          </label>

          <label className="block">
            <span className="text-slate-300 font-medium">Object Confidence: {form.obj_conf}</span>
            <input
              type="range"
              min="0.1"
              max="0.85"
              step="0.05"
              value={form.obj_conf}
              onChange={(e) => setForm({ ...form, obj_conf: parseFloat(e.target.value) })}
              className="mt-2 w-full accent-blue-500"
            />
          </label>

          <label className="block">
            <span className="text-slate-300 font-medium">Plate Confidence: {form.plate_conf}</span>
            <input
              type="range"
              min="0.1"
              max="0.85"
              step="0.05"
              value={form.plate_conf}
              onChange={(e) => setForm({ ...form, plate_conf: parseFloat(e.target.value) })}
              className="mt-2 w-full accent-blue-500"
            />
          </label>

          <label className="block">
            <span className="text-slate-300 font-medium">OCR Min Confidence: {form.ocr_min_conf}</span>
            <input
              type="range"
              min="0.2"
              max="0.9"
              step="0.05"
              value={form.ocr_min_conf}
              onChange={(e) => setForm({ ...form, ocr_min_conf: parseFloat(e.target.value) })}
              className="mt-2 w-full accent-blue-500"
            />
          </label>

          <label className="block">
            <span className="text-slate-300 font-medium">OCR Cache Interval (frames)</span>
            <input
              type="number"
              min="1"
              max="30"
              value={form.ocr_interval}
              onChange={(e) => setForm({ ...form, ocr_interval: parseInt(e.target.value || '6', 10) })}
              className="mt-1.5 w-full bg-[#0A111E] border border-[#22324D] rounded-md px-3 py-1.5 text-white"
            />
          </label>

          <label className="block sm:col-span-2">
            <span className="text-slate-300 font-medium">Inference Backend URL (Optional Remote Colab / Tunnel Host)</span>
            <input
              type="url"
              value={backendUrl}
              onChange={(e) => setBackendUrl(e.target.value)}
              placeholder="Leave blank for same-origin FastAPI (e.g. http://127.0.0.1:8080)"
              className="mt-1.5 w-full bg-[#0A111E] border border-[#22324D] rounded-md px-3 py-1.5 text-white placeholder-slate-500"
            />
          </label>
        </div>

        <div className="bg-[#0A111E] border border-[#1B2A42] rounded-md p-3 text-[11px] space-y-1">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-slate-300 font-semibold">Actual Active Hardware Status</span>
            <span className="font-mono text-blue-300">
              Backend: {hardware?.active_backend || 'Pending Verification'} (Requested: {hardware?.requested_backend || 'INTEL_GPU'})
            </span>
          </div>
          <div className="text-slate-400">
            Object: <span className="text-slate-200 font-mono">{hardware?.object_detector_device || 'PyTorch CPU'}</span> • Plate:{' '}
            <span className="text-slate-200 font-mono">{hardware?.plate_detector_device || 'PyTorch CPU'}</span> • OCR:{' '}
            <span className="text-slate-200 font-mono">{hardware?.ocr_device || 'CPU'}</span>
          </div>
          {hardware?.intel_gpu_available && (
            <div className="text-slate-400">
              Detected iGPU: <span className="text-slate-200">{hardware.intel_gpu_name}</span> (OpenVINO {hardware.openvino_version})
            </div>
          )}
          {hardware?.fallback_used && hardware?.fallback_reason && (
            <div className="text-amber-300">Fallback Notice: {hardware.fallback_reason}</div>
          )}
        </div>

        <div className="flex items-center gap-3 pt-2">
          <button
            type="submit"
            className="inline-flex items-center gap-1.5 bg-[#1D6CF2] hover:bg-blue-500 text-white text-xs font-medium px-4 py-2 rounded-md"
          >
            <Save className="w-3.5 h-3.5" />
            Save &amp; Apply Settings
          </button>
          {savedMsg && <span className="text-xs text-emerald-400">{savedMsg}</span>}
          {errorMsg && <span className="text-xs text-red-400">{errorMsg}</span>}
        </div>
      </form>

      {/* Controlled Human-in-the-Loop (HITL) Dataset Curation */}
      <div className="max-w-2xl bg-[#10192A] border border-[#1B2A42] rounded-lg p-5 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-bold text-white">Controlled Continuous Learning (HITL Curation Queue)</h3>
            <p className="text-[11px] text-slate-400 mt-0.5">
              {gate.policy || 'Zero silent weight mutation: flagged detections require human verification before entering hitl_curated/v1.'}
            </p>
          </div>
          <span className="text-[11px] font-mono bg-blue-500/15 text-blue-300 border border-blue-500/30 px-2.5 py-1 rounded">
            v1 Verified: {verifiedHitl.length} / {gate.recommended_min_samples ?? 25} • Gate: {gate.baseline_val_map50_95 ?? 0.6175}
          </span>
        </div>

        {pendingHitl.length === 0 ? (
          <div className="bg-[#0A111E] border border-[#1B2A42] rounded-md p-3 text-xs text-slate-400">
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
                <div key={item.sample_id} className="bg-[#0A111E] border border-[#22324D] rounded-md p-3 flex flex-col sm:flex-row items-start sm:items-center gap-3">
                  {item.thumbnail_b64 && (
                    <img src={item.thumbnail_b64} alt={item.sample_id} className="w-20 h-14 object-contain bg-black rounded border border-slate-700 shrink-0" />
                  )}
                  <div className="flex-1 min-w-0 grid grid-cols-1 sm:grid-cols-2 gap-2 text-xs w-full">
                    <input
                      type="text"
                      value={curEdit.cls}
                      onChange={(e) => setEditMap({ ...editMap, [item.sample_id]: { ...curEdit, cls: e.target.value } })}
                      placeholder="Class label"
                      className="bg-[#10192A] border border-[#22324D] rounded px-2 py-1 text-white"
                    />
                    <input
                      type="text"
                      value={curEdit.plate}
                      onChange={(e) => setEditMap({ ...editMap, [item.sample_id]: { ...curEdit, plate: e.target.value.toUpperCase() } })}
                      placeholder="Corrected plate text"
                      className="bg-[#10192A] border border-[#22324D] rounded px-2 py-1 font-mono text-white"
                    />
                    <div className="sm:col-span-2 text-[10.5px] text-slate-400">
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
                      className="inline-flex items-center gap-1 bg-emerald-600 hover:bg-emerald-500 text-white text-xs px-2.5 py-1.5 rounded"
                    >
                      <Check className="w-3.5 h-3.5" />
                      Verify
                    </button>
                    <button
                      type="button"
                      onClick={() => onVerifyHitl?.({ sample_id: item.sample_id, action: 'reject' })}
                      className="inline-flex items-center gap-1 bg-red-600/80 hover:bg-red-500 text-white text-xs px-2.5 py-1.5 rounded"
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
