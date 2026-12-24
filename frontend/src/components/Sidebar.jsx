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
          className="fixed inset-0 z-30 bg-black/75 lg:hidden"
          onClick={onCloseMobile}
        />
      )}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-[205px] shrink-0 bg-[#080808] border-r border-[#292929] flex flex-col justify-between transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div>
          <div className="flex items-center justify-between px-4 py-3 border-b border-[#292929] lg:hidden">
            <span className="text-sm font-semibold text-white">Navigation</span>
            <button type="button" onClick={onCloseMobile} className="text-[#A3A3A3] hover:text-white">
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
                  className={`group w-full flex items-center justify-between px-3 py-2 rounded-[9px] text-[13px] transition-all duration-200 text-left ${
                    isActive
                      ? 'bg-[#D9A441] hover:bg-[#F0BD55] text-[#000000] font-semibold shadow-sm'
                      : 'text-[#A3A3A3] hover:text-[#FFFFFF] hover:bg-[#202020]'
                  }`}
                >
                  <span className="flex items-center gap-2.5 truncate">
                    <Icon
                      className={`w-4 h-4 shrink-0 transition-colors duration-200 ${
                        isActive ? 'text-[#000000]' : 'text-[#737373] group-hover:text-[#D9A441]'
                      }`}
                    />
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

        <div className="px-4 py-4 text-[11px] leading-snug text-[#737373] border-t border-[#292929]">
          <div className="text-[#A3A3A3] font-medium">Precision Surveillance</div>
          <div>Gold Edition ANPR</div>
        </div>
      </aside>
    </>
  )
}
