import { useEffect, useMemo, useRef, useState } from 'react'
import ForceGraph3D from 'react-force-graph-3d'
import { useApp } from '../state'
import SphereCanvas from '../components/SphereCanvas'

const hasWebGL = (() => { try { const c = document.createElement('canvas'); return !!(c.getContext('webgl2') || c.getContext('webgl')) } catch { return false } })()
const PAL = ['#5b7cff', '#ff8a4c', '#2fb67c', '#c05bff', '#e5b53a', '#ef5b7a', '#36b5d6', '#8a8f98']
export default function Graph3D() {
  const A = useApp()
  const box = useRef<HTMLDivElement>(null)
  const fg = useRef<any>(null)
  const [w, setW] = useState(800)
  const [filter, setFilter] = useState('')
  const [hl, setHl] = useState(true)
  useEffect(() => { const ro = new ResizeObserver(e => setW(e[0].contentRect.width)); box.current && ro.observe(box.current); return () => ro.disconnect() }, [])
  const types = useMemo(() => [...new Set(A.graph.nodes.map((n: any) => n.type))] as string[], [A.graph])
  const color = (t: string) => PAL[types.indexOf(t) % PAL.length]
  // Place every node on a sphere (Fibonacci lattice), grouped by type order for readable clusters.
  const data = useMemo(() => {
    const R = 150, N = A.graph.nodes.length || 1
    const sorted = [...A.graph.nodes].sort((a: any, b: any) => a.type.localeCompare(b.type))
    const nodes = sorted.map((n: any, i: number) => {
      const y = 1 - (2 * (i + 0.5)) / N, r = Math.sqrt(1 - y * y), th = Math.PI * (1 + Math.sqrt(5)) * i
      return { ...n, fx: R * r * Math.cos(th), fy: R * y, fz: R * r * Math.sin(th) }
    })
    return { nodes, links: A.graph.links.map((l: any) => ({ ...l })) }
  }, [A.graph])
  const last = A.last[A.mode] || A.last.graph
  const lastNodes = new Set<string>(hl && last?.subgraph ? last.subgraph.nodes : [])
  const lastEdges = new Set<string>(hl && last?.subgraph ? last.subgraph.edges : [])
  const toggleN = (id: string) => { const s = new Set(A.inactiveNodes); s.has(id) ? s.delete(id) : s.add(id); A.setInactiveNodes(s) }
  const toggleE = (id: string) => { const s = new Set(A.inactiveEdges); s.has(id) ? s.delete(id) : s.add(id); A.setInactiveEdges(s) }
  const visible = A.graph.nodes.filter((n: any) => n.label.toLowerCase().includes(filter.toLowerCase()))
  const nOn = A.graph.nodes.length - A.inactiveNodes.size, eOn = A.graph.links.length - A.inactiveEdges.size
  const light = document.documentElement.dataset.theme === 'light'
  const dim = light ? '#c9c4ba' : '#3a3a42'

  return (
    <>
      <h1 className="serif">The corpus, as a sphere.</h1>
      <p className="lede">Entities and relationships extracted from your documents. Click a node or edge (or use the list) to deselect it — deselected parts are excluded from Graph RAG traversal on your next query.</p>
      <div className="grid side">
        <div className="card">
          <h3>Active subgraph</h3>
          <div className="kv">Nodes <b>{nOn} / {A.graph.nodes.length}</b></div>
          <div className="kv">Edges <b>{eOn} / {A.graph.links.length}</b></div>
          <div className="row" style={{ margin: '8px 0' }}>
            <button className="btn" onClick={() => { A.setInactiveNodes(new Set()); A.setInactiveEdges(new Set()) }}>Select all</button>
            <button className="btn" onClick={() => A.setInactiveNodes(new Set(A.graph.nodes.map((n: any) => n.id)))}>None</button>
          </div>
          <label className="row" style={{ fontSize: 13 }}><input type="checkbox" checked={hl} onChange={e => setHl(e.target.checked)} /> Highlight last query's subgraph</label>
          <input type="text" placeholder="Filter nodes…" value={filter} onChange={e => setFilter(e.target.value)} style={{ width: '100%', margin: '8px 0' }} />
          <div className="list">
            {visible.slice(0, 200).map((n: any) => (
              <label key={n.id}><input type="checkbox" checked={!A.inactiveNodes.has(n.id)} onChange={() => toggleN(n.id)} />
                <span className="dot" style={{ background: color(n.type) }} />{n.label}</label>))}
          </div>
        </div>
        <div className="graphbox" ref={box}>
          {!A.graph.nodes.length && <div className="empty" style={{ paddingTop: 260 }}>Ingest documents in Tab 1 to build the graph.</div>}
          {!!A.graph.nodes.length && !hasWebGL && <SphereCanvas width={w} height={640} nodes={data.nodes} links={data.links}
            nodeColor={(n: any) => A.inactiveNodes.has(n.id) ? dim : lastNodes.has(n.id) ? '#ffcf3d' : color(n.type)}
            linkColor={(l: any) => A.inactiveEdges.has(l.id) || A.inactiveNodes.has(l.source.id ?? l.source) || A.inactiveNodes.has(l.target.id ?? l.target) ? dim : lastEdges.has(l.id) ? '#ffcf3d' : (light ? '#8e8a80' : '#6b6b76')}
            linkWidth={(l: any) => lastEdges.has(l.id) ? 2.2 : 0.6} onNodeClick={(n: any) => toggleN(n.id)} onLinkClick={(l: any) => toggleE(l.id)} />}
          {!!A.graph.nodes.length && hasWebGL && <ForceGraph3D ref={fg} onEngineStop={() => fg.current?.cameraPosition({ z: 360 })} cooldownTicks={1} width={w} height={640} graphData={data} backgroundColor="rgba(0,0,0,0)"
            nodeLabel={(n: any) => `${n.label} · ${n.type}`} linkLabel={(l: any) => l.relation}
            nodeVal={(n: any) => 1 + Math.min(n.degree, 8) / 2} enableNodeDrag={false}
            nodeColor={(n: any) => A.inactiveNodes.has(n.id) ? dim : lastNodes.has(n.id) ? '#ffcf3d' : color(n.type)}
            nodeOpacity={0.95}
            linkColor={(l: any) => A.inactiveEdges.has(l.id) || A.inactiveNodes.has(l.source.id ?? l.source) || A.inactiveNodes.has(l.target.id ?? l.target) ? dim : lastEdges.has(l.id) ? '#ffcf3d' : (light ? '#8e8a80' : '#6b6b76')}
            linkWidth={(l: any) => lastEdges.has(l.id) ? 2.2 : 0.6} linkOpacity={0.55} linkDirectionalArrowLength={2.5} linkDirectionalArrowRelPos={1}
            onNodeClick={(n: any) => toggleN(n.id)} onLinkClick={(l: any) => toggleE(l.id)} />}
          {!hasWebGL && <div className="legend" style={{ left: 'auto', right: 14, top: 12, bottom: 'auto' }}>No WebGL: software renderer · drag to rotate · scroll to zoom</div>}
          <div className="legend">{types.map(t => <span key={t} style={{ marginRight: 10 }}><span className="dot" style={{ background: color(t) }} />{t}</span>)}</div>
        </div>
      </div>
    </>
  )
}
