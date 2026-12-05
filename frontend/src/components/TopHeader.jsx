import React from 'react'
import { Bell, Menu, Search } from 'lucide-react'

export default function TopHeader({
  searchQuery,
  onSearchChange,
  onSearchSubmit,
  alertCount,
  onOpenAlerts,
  onToggleSidebar,
}) {
  return (
    <header className="h-[60px] shrink-0 bg-[#0B121F] border-b border-[#182439] px-4 flex items-center justify-between gap-4 select-none">
      {/* Left: Mobile toggle + Blue Shield Emblem + Title/Subtitle */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onToggleSidebar}
          className="lg:hidden p-1.5 rounded-md text-slate-400 hover:text-white hover:bg-[#142035] transition-colors"
          aria-label="Toggle navigation"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2.5 min-w-0">
          {/* Shield + Lens SVG emblem closely replicating reference VisionGuard logo */}
          <div className="w-9 h-9 rounded-lg flex items-center justify-center shrink-0">
            <svg viewBox="0 0 36 38" className="w-8 h-8" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path
                d="M18 2L4 7.5V17.8C4 26.9 9.95 35.15 18 37.5C26.05 35.15 32 26.9 32 17.8V7.5L18 2Z"
                fill="#1D6CF2"
                stroke="#60A5FA"
                strokeWidth="1.4"
              />
              <path
                d="M18 5.2L7.2 9.4V17.6C7.2 24.9 11.8 31.6 18 33.7C24.2 31.6 28.8 24.9 28.8 17.6V9.4L18 5.2Z"
                fill="#0D192E"
              />
              <ellipse cx="18" cy="18.2" rx="7.2" ry="4.5" stroke="#3B82F6" strokeWidth="1.8" />
              <circle cx="18" cy="18.2" r="2.3" fill="#60A5FA" />
            </svg>
          </div>
          <div className="truncate">
            <h1 className="text-[17px] font-bold tracking-tight text-white leading-none">
              AI VisionGuard
            </h1>
            <p className="text-[9.5px] font-medium tracking-[0.13em] text-slate-400 uppercase mt-1 truncate">
              INTELLIGENT AI SURVEILLANCE SYSTEM
            </p>
          </div>
        </div>
      </div>

      {/* Right: Search Bar + Notification Bell + Circular Avatar */}
      <div className="flex items-center gap-3">
        <form
          onSubmit={(e) => {
            e.preventDefault()
            onSearchSubmit()
          }}
          className="relative hidden sm:block"
        >
          <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search people, vehicles, plates, or events..."
            className="w-60 md:w-80 bg-[#111B2E] border border-[#1E2C45] focus:border-[#2563EB] focus:outline-none rounded-md pl-8 pr-3 py-1.5 text-xs text-slate-100 placeholder-slate-500 transition-colors"
          />
        </form>

        <button
          type="button"
          onClick={onOpenAlerts}
          className="relative p-2 rounded-md text-slate-400 hover:text-white hover:bg-[#142035] transition-colors"
          title="View real detection alerts"
        >
          <Bell className="w-[18px] h-[18px]" />
          {alertCount > 0 && (
            <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-red-500 ring-2 ring-[#0B121F]" />
          )}
        </button>

        <div
          className="w-8 h-8 rounded-full bg-[#243752] border border-[#344C70] flex items-center justify-center text-xs font-semibold text-white shrink-0"
          title="AI VisionGuard Operator"
        >
          V
        </div>
      </div>
    </header>
  )
}
