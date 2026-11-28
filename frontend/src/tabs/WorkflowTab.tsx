import { useEffect, useMemo, useState } from 'react'
import ReactFlow, { Background, Controls, MarkerType, Position, type Edge, type Node } from 'reactflow'
import 'reactflow/dist/style.css'
import { Play } from 'lucide-react'
import { api, ms } from '../api'
import { useApp } from '../state'

const POS: Record<string, [number, number]> = {
  route: [0, 160], bm25: [250, 60], dense: [250, 260], rrf: [520, 160], rerank: [780, 160], guardrail: [1040, 160], synthesize: [1300, 160],
  extract_entities: [250, 60], traverse: [520, 60], vector: [250, 260], merge: [780, 160],
}
const LOCKED = new Set(['guardrail'])   // safety stage: the server refuses to bypass it unless ALLOW_GUARDRAIL_BYPASS=1
export default function WorkflowTab() {
  const A = useApp()
  const [wf, setWf] = useState<any>(null)
  const [offEdges, setOffEdges] = useState<Set<string>>(new Set())
  const [q, setQ] = useState('A patient on warfarin is prescribed fluconazole. How often must INR be checked?')
  const [res, setRes] = useState<any>(null)
  const [busy, setBusy] = useState(false); const [err, setErr] = useState('')
  useEffect(() => { api.workflow().then(setWf) }, [])
  const g = wf?.[A.mode]
  // A node is bypassed if toggled off, or if every incoming conditional edge has been switched off.
  const bypassed = useMemo(() => {
    if (!g) return new Set<string>()
    const s = new Set<string>(A.disabled)
    g.nodes.forEach((n: any) => { const inc = g.edges.filter((e: any) => e.target === n.id); if (inc.length && inc.every((e: any) => offEdges.has(e.id))) s.add(n.id) })
    return s
  }, [g, A.disabled, offEdges])
  const trace: Record<string, any> = Object.fromEntries((res?.trace || []).map((t: any) => [t.node, t]))
  const nodes: Node[] = (g?.nodes || []).map((n: any) => ({
    id: n.id, position: { x: POS[n.id]?.[0] ?? 0, y: POS[n.id]?.[1] ?? 0 }, draggable: false, sourcePosition: Position.Right, targetPosition: Position.Left,
    data: { label: <div className={'rf-node' + (bypassed.has(n.id) ? ' off' : '') + (trace[n.id]?.status === 'ran' ? ' ran' : '')}>
      <b>{n.label}</b><small>{LOCKED.has(n.id) ? 'locked · always on' : bypassed.has(n.id) ? 'bypassed' : trace[n.id] ? ms(trace[n.id].ms) : 'enabled'}</small></div> },
    style: { background: 'transparent', border: 0, padding: 0, width: 'auto' },
  }))
  const edges: Edge[] = (g?.edges || []).map((e: any) => ({
    ...e, animated: !offEdges.has(e.id) && !bypassed.has(e.target), markerEnd: { type: MarkerType.ArrowClosed },
    style: { strokeDasharray: offEdges.has(e.id) ? '5 5' : undefined, opacity: offEdges.has(e.id) ? .35 : 1, strokeWidth: 2 },
  }))
  const toggleNode = (id: string) => LOCKED.has(id) || A.setDisabled(A.disabled.includes(id) ? A.disabled.filter(x => x !== id) : [...A.disabled, id])
  const toggleEdge = (id: string) => { if (LOCKED.has(id.split('->')[1])) return; const s = new Set(offEdges); s.has(id) ? s.delete(id) : s.add(id); setOffEdges(s) }
  const run = async () => {
    setBusy(true); setErr('')
    try { const r = await api.query(A.queryBody(q, { mode: A.mode, disabled: [...bypassed] })); setRes(r); A.setLast(A.mode, r) } catch (e: any) { setErr(e.message) }
    setBusy(false)
  }
  return (
    <>
      <h1 className="serif">The pipeline, live.</h1>
      <p className="lede">The LangGraph state machine behind each mode. Click a stage to bypass it, click an edge to cut that conditional path, then run a query to test the modified pipeline. The Guardrail Check is a safety stage and stays locked on.</p>
      <div className="row" style={{ marginBottom: 12 }}>
        <div className="seg"><button className={A.mode === 'hybrid' ? 'on' : ''} onClick={() => A.setMode('hybrid')}>Hybrid RAG</button><button className={A.mode === 'graph' ? 'on' : ''} onClick={() => A.setMode('graph')}>Graph RAG</button></div>
        <button className="btn" onClick={() => { A.setDisabled([]); setOffEdges(new Set()) }}>Reset</button>
        {bypassed.size > 0 && <span className="pill warn">{bypassed.size} stage(s) bypassed</span>}
      </div>
      <div className="flowbox"><ReactFlow key={A.mode} nodes={nodes} edges={edges} fitView nodesConnectable={false} onNodeClick={(_, n) => toggleNode(n.id)} onEdgeClick={(_, e) => toggleEdge(e.id)} proOptions={{ hideAttribution: true }}>
        <Background gap={22} color="var(--line)" /><Controls showInteractive={false} /></ReactFlow></div>
      <div className="cmdbar" style={{ position: 'static' }}>
        <input value={q} onChange={e => setQ(e.target.value)} onKeyDown={e => e.key === 'Enter' && run()} />
        <button className="go" onClick={run} disabled={busy} aria-label="Run">{busy ? <span className="spin" /> : <Play size={16} />}</button>
      </div>
      {err && <div className="err">{err}</div>}
      {res?.warnings?.map((w: string) => <div key={w} className="err">⚠ {w}</div>)}
      {res && <div className="card" style={{ marginTop: 14 }}>
        <h3>Stage trace · {ms(res.kpis.latency_ms)} total</h3>
        <div className="row">{res.trace.map((t: any) => <span key={t.node} className={'pill ' + (t.status === 'ran' ? 'ok' : 'warn')}>{t.node}: {t.status === 'ran' ? ms(t.ms) : 'bypassed'}</span>)}</div>
        <p style={{ color: 'var(--muted)' }}>Retrieved: {res.context.map((c: any) => c.section).join(', ') || 'nothing'}</p>
      </div>}
    </>
  )
}
