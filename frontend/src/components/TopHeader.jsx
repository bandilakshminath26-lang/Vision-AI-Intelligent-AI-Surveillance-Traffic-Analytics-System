import React from 'react'
import { Bell, LogIn, LogOut, Menu, Search } from 'lucide-react'

export default function TopHeader({
  searchQuery,
  onSearchChange,
  onSearchSubmit,
  alertCount,
  onOpenAlerts,
  onToggleSidebar,
  authUser,
  onOpenAuth,
  onLogout,
}) {
  return (
    <header className="h-[60px] shrink-0 bg-[#000000] border-b border-[#292929] px-4 flex items-center justify-between gap-4 select-none">
      {/* Left: Mobile toggle + Gold Vision Shield Emblem + White Title & Grey Subtitle */}
      <div className="flex items-center gap-3 min-w-0">
        <button
          type="button"
          onClick={onToggleSidebar}
          className="lg:hidden p-1.5 rounded-lg text-[#A3A3A3] hover:text-white hover:bg-[#202020] transition-colors duration-200"
          aria-label="Toggle navigation"
        >
          <Menu className="w-5 h-5" />
        </button>

        <div className="flex items-center gap-2.5 min-w-0">
          <div className="w-9 h-9 rounded-lg flex items-center justify-center shrink-0">
            <svg viewBox="0 0 36 38" className="w-8 h-8" fill="none" xmlns="http://www.w3.org/2000/svg">
              <path
                d="M18 2L4 7.5V17.8C4 26.9 9.95 35.15 18 37.5C26.05 35.15 32 26.9 32 17.8V7.5L18 2Z"
                fill="#D9A441"
                stroke="#F0BD55"
                strokeWidth="1.4"
              />
              <path
                d="M18 5.2L7.2 9.4V17.6C7.2 24.9 11.8 31.6 18 33.7C24.2 31.6 28.8 24.9 28.8 17.6V9.4L18 5.2Z"
                fill="#080808"
              />
              <ellipse cx="18" cy="18.2" rx="7.2" ry="4.5" stroke="#D9A441" strokeWidth="1.8" />
              <circle cx="18" cy="18.2" r="2.3" fill="#F0BD55" />
            </svg>
          </div>
          <div className="truncate">
            <h1 className="text-[17px] font-bold tracking-tight text-[#FFFFFF] leading-none">
              Vision
            </h1>
            <p className="text-[9.5px] font-medium tracking-[0.14em] text-[#A3A3A3] uppercase mt-1 truncate">
              INTELLIGENT AI SURVEILLANCE SYSTEM
            </p>
          </div>
        </div>
      </div>

      {/* Right: Dark Search Input with Gold Icon + Notification Bell + Account Status */}
      <div className="flex items-center gap-3">
        <form
          onSubmit={(e) => {
            e.preventDefault()
            onSearchSubmit()
          }}
          className="relative hidden sm:block"
        >
          <Search className="w-3.5 h-3.5 text-[#D9A441] absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Search people, vehicles, plates, or events..."
            className="w-60 md:w-80 bg-[#101010] border border-[#292929] hover:border-[#404040] focus:border-[#D9A441] focus:outline-none rounded-[10px] pl-8 pr-3 py-1.5 text-xs text-[#FFFFFF] placeholder-[#737373] transition-colors duration-200"
          />
        </form>

        <button
          type="button"
          onClick={onOpenAlerts}
          className="relative p-2 rounded-lg text-[#A3A3A3] hover:text-white hover:bg-[#202020] border border-transparent hover:border-[#292929] transition-colors duration-200"
          title="View real detection alerts"
        >
          <Bell className="w-[18px] h-[18px]" />
          {alertCount > 0 && (
            <span className="absolute top-1.5 right-1.5 w-2 h-2 rounded-full bg-[#EF4444] ring-2 ring-[#000000]" />
          )}
        </button>

        {authUser && !authUser.is_anonymous_local ? (
          <div className="flex items-center gap-2">
            <div
              className="hidden md:flex items-center gap-1.5 px-2.5 py-1 rounded-[8px] bg-[#151515] border border-[#292929] text-[11px] text-[#FFFFFF]"
              title={`${authUser.email} (${authUser.role})`}
            >
              <span className="w-1.5 h-1.5 rounded-full bg-[#00D68F]" />
              <span className="max-w-[120px] truncate">{authUser.full_name || authUser.email}</span>
              <span className="text-[9.5px] font-mono uppercase text-[#D9A441]">{authUser.role}</span>
            </div>
            <button
              type="button"
              onClick={onLogout}
              className="p-2 rounded-lg text-[#A3A3A3] hover:text-[#FFFFFF] hover:bg-[#202020] border border-[#292929] transition-colors duration-200"
              title="Sign Out"
            >
              <LogOut className="w-4 h-4" />
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={onOpenAuth}
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-[8px] bg-[#151515] hover:bg-[#202020] border border-[#D9A441]/50 text-xs font-medium text-[#F0BD55] transition-colors duration-200 shrink-0"
            title="Connect or Pair Local Engine"
          >
            <LogIn className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">Connect Engine</span>
          </button>
        )}
      </div>
    </header>
  )
}
