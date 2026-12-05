import React from 'react'
import {
  AlertTriangle,
  BarChart3,
  Car,
  Cctv,
  CreditCard,
  FileText,
  PlaySquare,
  Search,
  Settings,
  Video,
  X,
} from 'lucide-react'

const MENU_ITEMS = [
  { id: 'live', label: 'Live View', icon: Video },
  { id: 'cameras', label: 'Cameras', icon: Cctv },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'alerts', label: 'Alerts', icon: AlertTriangle, hasBadge: true },
  { id: 'recordings', label: 'Recordings', icon: PlaySquare },
  { id: 'people', label: 'People Search', icon: Search },
  { id: 'vehicles', label: 'Vehicle Search', icon: Car },
  { id: 'plates', label: 'Number Plate Search', icon: CreditCard },
  { id: 'reports', label: 'Reports', icon: FileText },
  { id: 'settings', label: 'Settings', icon: Settings },
]

export default function Sidebar({ activeTab, onSelectTab, alertCount, mobileOpen, onCloseMobile }) {
  return (
    <>
      {mobileOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/60 lg:hidden"
          onClick={onCloseMobile}
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-[205px] shrink-0 bg-[#0B121F] border-r border-[#182439] flex flex-col justify-between transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div>
          <div className="flex items-center justify-between px-4 py-3 border-b border-[#182439] lg:hidden">
            <span className="text-sm font-semibold text-white">Navigation</span>
            <button type="button" onClick={onCloseMobile} className="text-slate-400 hover:text-white">
              <X className="w-4 h-4" />
            </button>
          </div>

          <nav className="px-2.5 py-3 space-y-1">
            {MENU_ITEMS.map((item) => {
              const Icon = item.icon
              const isActive = activeTab === item.id
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => {
                    onSelectTab(item.id)
                    onCloseMobile()
                  }}
                  className={`w-full flex items-center justify-between px-3 py-2 rounded-md text-[13px] transition-colors text-left ${
                    isActive
                      ? 'bg-[#1D6CF2] text-white font-medium shadow-sm'
                      : 'text-slate-400 hover:text-slate-100 hover:bg-[#131E33]'
                  }`}
                >
                  <span className="flex items-center gap-2.5 truncate">
                    <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-white' : 'text-slate-400'}`} />
                    <span className="truncate">{item.label}</span>
                  </span>

                  {item.hasBadge && alertCount > 0 && (
                    <span className="ml-2 min-w-[18px] h-[18px] px-1 rounded-full bg-[#EF4444] text-[10px] font-bold text-white flex items-center justify-center tabular-nums">
                      {alertCount > 99 ? '99+' : alertCount}
                    </span>
                  )}
                </button>
              )
            })}
          </nav>
        </div>

        <div className="px-4 py-4 text-[11px] leading-snug text-slate-500 border-t border-[#141F32]/60">
          <div>Smarter Surveillance</div>
          <div>Precision AI ANPR</div>
        </div>
      </aside>
    </>
  )
}
