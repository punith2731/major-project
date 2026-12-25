import React from 'react';

export function SectionCard({ title, subtitle, right, children, className = '' }) {
  return (
    <section className={`enterprise-card p-5 ${className}`}>
      {(title || subtitle || right) && (
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 mb-4">
          <div>
            {title && <h2 className="text-sm font-semibold text-slate-900">{title}</h2>}
            {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
          </div>
          {right && <div className="shrink-0">{right}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function KpiCard({ label, value, subtitle, badge, accent = 'blue' }) {
  const accentMap = {
    blue: 'bg-blue-50 text-blue-700 border-blue-200',
    navy: 'bg-slate-100 text-slate-800 border-slate-200',
    green: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    amber: 'bg-amber-50 text-amber-700 border-amber-200',
    red: 'bg-red-50 text-red-700 border-red-200',
  };

  return (
    <div className="enterprise-card p-4 flex flex-col justify-between">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium text-slate-500">{label}</span>
        {badge && (
          <span className={`px-2 py-0.5 text-[10px] font-semibold rounded-full border ${accentMap[accent] || accentMap.blue}`}>
            {badge}
          </span>
        )}
      </div>
      <div className="mt-2">
        <div className="text-2xl font-semibold text-slate-900 tabular-nums tracking-tight">
          {value}
        </div>
        {subtitle && <div className="text-xs text-slate-500 mt-1">{subtitle}</div>}
      </div>
    </div>
  );
}

export function StatusBadge({ status }) {
  const styles = {
    HEALTHY: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    ACTIVE: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    COMPLETED: 'bg-emerald-50 text-emerald-700 border-emerald-200',
    RUNNING: 'bg-blue-50 text-blue-700 border-blue-200',
    WARNING: 'bg-amber-50 text-amber-700 border-amber-200',
    QUEUED: 'bg-amber-50 text-amber-700 border-amber-200',
    DEADLINE_MISSED: 'bg-orange-50 text-orange-700 border-orange-200',
    CRITICAL: 'bg-red-50 text-red-700 border-red-200',
    REJECTED: 'bg-red-50 text-red-700 border-red-200',
  };

  const label = status === 'CRITICAL' ? 'OVERLOADED' : status;

  return (
    <span className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full text-[11px] font-medium border ${styles[status] || 'bg-slate-100 text-slate-700 border-slate-200'}`}>
      <span className="w-1.5 h-1.5 rounded-full bg-current" />
      {label}
    </span>
  );
}

export function ProgressBar({ label, valuePct, detail }) {
  const pct = Math.min(100, Math.max(0, Number(valuePct || 0)));
  const fill = pct >= 85 ? 'bg-red-600' : pct >= 70 ? 'bg-amber-500' : 'bg-blue-600';

  return (
    <div>
      <div className="flex items-center justify-between text-xs mb-1">
        <span className="text-slate-600 font-medium">{label}</span>
        <span className="font-semibold text-slate-900 tabular-nums">{pct.toFixed(1)}%</span>
      </div>
      <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden border border-slate-200/70">
        <div className={`h-full ${fill} transition-all duration-200`} style={{ width: `${pct}%` }} />
      </div>
      {detail && <div className="text-[11px] text-slate-500 mt-1 tabular-nums">{detail}</div>}
    </div>
  );
}

export function LoadingState({ message = 'Loading live data from backend...' }) {
  return (
    <div className="enterprise-card p-8 flex items-center justify-center gap-3 text-sm text-slate-500">
      <svg className="w-4 h-4 animate-spin text-blue-600" fill="none" viewBox="0 0 24 24">
        <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4" />
        <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8v4a4 4 0 00-4 4H4z" />
      </svg>
      <span>{message}</span>
    </div>
  );
}

export function EmptyState({ message }) {
  return (
    <div className="rounded-lg border border-dashed border-slate-300 bg-slate-50/70 p-6 text-center text-xs text-slate-500">
      {message}
    </div>
  );
}

export function ErrorAlert({ message, onDismiss }) {
  if (!message) return null;
  return (
    <div className="rounded-lg border border-red-200 bg-red-50 px-4 py-2.5 text-xs text-red-700 flex items-center justify-between gap-4">
      <span>{message}</span>
      {onDismiss && (
        <button onClick={onDismiss} className="text-red-700 hover:text-red-900 font-semibold cursor-pointer">
          Dismiss
        </button>
      )}
    </div>
  );
}

export const LIGHT_TOOLTIP_STYLE = {
  backgroundColor: '#ffffff',
  borderColor: '#cbd5e1',
  borderRadius: '8px',
  fontSize: '12px',
  color: '#0f172a',
  boxShadow: '0 4px 12px rgba(15, 23, 42, 0.08)',
};
