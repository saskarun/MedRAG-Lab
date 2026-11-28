export default function Gauge({ value, label, display, color = 'var(--accent)', sub }: { value: number | null | undefined; label: string; display?: string; color?: string; sub?: string }) {
  const v = value == null ? 0 : Math.max(0, Math.min(1, value))
  const R = 52, C = Math.PI * R
  return (
    <div className="gauge" aria-label={`${label} ${display ?? ''}`}>
      <svg viewBox="0 0 130 78" width="100%">
        <path d="M13 65 A52 52 0 0 1 117 65" fill="none" stroke="var(--track)" strokeWidth="11" strokeLinecap="round" />
        <path d="M13 65 A52 52 0 0 1 117 65" fill="none" stroke={color} strokeWidth="11" strokeLinecap="round" strokeDasharray={`${C * v} ${C}`} style={{ transition: 'stroke-dasharray .6s cubic-bezier(.2,.8,.2,1)' }} />
        <text x="65" y="60" textAnchor="middle" className="g-val">{value == null ? '—' : display}</text>
      </svg>
      <div className="g-label">{label}</div>
      {sub && <div className="g-sub">{sub}</div>}
    </div>
  )
}
