import { useEffect, useRef } from 'react'

interface Props {
  nodes: any[]; links: any[]; width: number; height: number
  nodeColor: (n: any) => string; linkColor: (l: any) => string; linkWidth: (l: any) => number
  onNodeClick: (n: any) => void; onLinkClick: (l: any) => void
}

/** Canvas2D fallback for the 3D sphere (no WebGL needed): perspective projection, drag to rotate, wheel to zoom, click to toggle. */
export default function SphereCanvas(p: Props) {
  const ref = useRef<HTMLCanvasElement>(null)
  const st = useRef({ yaw: 0.4, pitch: 0.3, zoom: 1, drag: false, moved: 0, lx: 0, ly: 0, hover: null as any, proj: [] as any[], auto: true })
  const props = useRef(p); props.current = p
  const tip = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const cv = ref.current!, ctx = cv.getContext('2d')!
    let raf = 0
    const dpr = window.devicePixelRatio || 1
    const frame = () => {
      const { nodes, links, width: W, height: H } = props.current, s = st.current
      if (cv.width !== W * dpr || cv.height !== H * dpr) { cv.width = W * dpr; cv.height = H * dpr }
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, W, H)
      if (s.auto && !s.drag) s.yaw += 0.0025
      const cy = Math.cos(s.yaw), sy = Math.sin(s.yaw), cp = Math.cos(s.pitch), sp = Math.sin(s.pitch)
      const F = 520, scale = Math.min(W, H) / 400 * s.zoom
      const pos = new Map<string, any>()
      for (const n of nodes) {
        const x1 = n.fx * cy + n.fz * sy, z1 = -n.fx * sy + n.fz * cy
        const y2 = n.fy * cp - z1 * sp, z2 = n.fy * sp + z1 * cp
        const k = (F / (F + z2)) * scale
        pos.set(n.id, { n, x: W / 2 + x1 * k, y: H / 2 + y2 * k, z: z2, k })
      }
      s.proj = [...pos.values()]
      ctx.lineCap = 'round'
      for (const l of links) {
        const a = pos.get(l.source.id ?? l.source), b = pos.get(l.target.id ?? l.target)
        if (!a || !b) continue
        ctx.globalAlpha = Math.max(0.12, 0.65 - (a.z + b.z) / 600)
        ctx.strokeStyle = props.current.linkColor(l); ctx.lineWidth = props.current.linkWidth(l)
        ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke()
      }
      for (const q of [...s.proj].sort((a, b) => b.z - a.z)) {
        ctx.globalAlpha = Math.max(0.35, 1 - (q.z + 150) / 420)
        ctx.fillStyle = props.current.nodeColor(q.n)
        const r = (3 + Math.min(q.n.degree, 8) * 0.45) * q.k
        ctx.beginPath(); ctx.arc(q.x, q.y, s.hover === q.n ? r + 2 : r, 0, 7); ctx.fill()
      }
      ctx.globalAlpha = 1
      raf = requestAnimationFrame(frame)
    }
    raf = requestAnimationFrame(frame)
    return () => cancelAnimationFrame(raf)
  }, [])

  const pick = (e: React.MouseEvent) => {
    const r = ref.current!.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top
    let best: any = null, bd = 1e9
    for (const q of st.current.proj) { const d = Math.hypot(q.x - x, q.y - y) - (3 + Math.min(q.n.degree, 8) * .45) * q.k; if (d < bd) { bd = d; best = q } }
    if (best && bd < 6) return { node: best.n, x, y }
    // edge hit-test (distance to segment)
    const m = new Map(st.current.proj.map((q: any) => [q.n.id, q]))
    let el: any = null, ed = 5
    for (const l of props.current.links) {
      const a: any = m.get(l.source.id ?? l.source), b: any = m.get(l.target.id ?? l.target); if (!a || !b) continue
      const dx = b.x - a.x, dy = b.y - a.y, t = Math.max(0, Math.min(1, ((x - a.x) * dx + (y - a.y) * dy) / (dx * dx + dy * dy || 1)))
      const d = Math.hypot(x - (a.x + t * dx), y - (a.y + t * dy)); if (d < ed) { ed = d; el = l }
    }
    return { link: el, x, y }
  }
  return (
    <>
      <canvas ref={ref} style={{ width: p.width, height: p.height, cursor: 'grab', display: 'block' }}
        onMouseDown={e => { const s = st.current; s.drag = true; s.moved = 0; s.lx = e.clientX; s.ly = e.clientY }}
        onMouseUp={e => { const s = st.current; s.drag = false; if (s.moved < 4) { const h: any = pick(e); h.node ? p.onNodeClick(h.node) : h.link && p.onLinkClick(h.link) } }}
        onMouseLeave={() => { st.current.drag = false; st.current.hover = null; if (tip.current) tip.current.style.display = 'none' }}
        onWheel={e => { st.current.zoom = Math.max(0.5, Math.min(3, st.current.zoom * (e.deltaY < 0 ? 1.08 : 0.92))) }}
        onMouseMove={e => {
          const s = st.current
          if (s.drag) { s.yaw += (e.clientX - s.lx) * 0.006; s.pitch = Math.max(-1.5, Math.min(1.5, s.pitch + (e.clientY - s.ly) * 0.006)); s.moved += Math.abs(e.clientX - s.lx) + Math.abs(e.clientY - s.ly); s.lx = e.clientX; s.ly = e.clientY; return }
          const h: any = pick(e); s.hover = h.node || null
          if (tip.current) { const t = h.node ? `${h.node.label} · ${h.node.type}` : h.link ? h.link.relation : ''; tip.current.style.display = t ? 'block' : 'none'; tip.current.textContent = t; tip.current.style.left = h.x + 12 + 'px'; tip.current.style.top = h.y + 12 + 'px' }
        }} />
      <div ref={tip} className="legend" style={{ display: 'none', position: 'absolute', bottom: 'auto', pointerEvents: 'none' }} />
    </>
  )
}
