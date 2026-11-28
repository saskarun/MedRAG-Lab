import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, ms, pct } from '../api'
import { useApp } from '../state'
import Answer from '../components/Answer'
import BenchSummary from '../components/BenchSummary'

export default function Compare() {
  const A = useApp()
  const [qs, setQs] = useState<any[]>([])
  const [q, setQ] = useState('A patient on warfarin is prescribed fluconazole and needs extra INR tests. Are these additional PT/INR tests covered, under which CPT code, and is the annual frequency limit applied?')
  const [bid, setBid] = useState('q8'); const [res, setRes] = useState<any>(null)
  const [busy, setBusy] = useState(false); const [err, setErr] = useState(''); const [rep, setRep] = useState(3)
  useEffect(() => { api.questions().then(setQs) }, [])
  const pick = (id: string) => { setBid(id); const x = qs.find(v => v.id === id); if (x) { setQ(x.question); A.setArea(x.practice_area) } }
  const run = async () => { setBusy(true); setErr(''); try { setRes(await api.compare(A.queryBody(q, { benchmark_id: bid || null }))) } catch (e: any) { setErr(e.message) } setBusy(false) }
  const bench = async () => { setBusy(true); setErr(''); try { A.setBench(await api.benchmark({ hyper: A.hyper, repeats: rep })) } catch (e: any) { setErr(e.message) } setBusy(false) }
  const H = res?.hybrid, G = res?.graph
  const cell = (a: any, b: any, f: (v: any) => string, hi = true) => {
    const w = a == null || b == null || a === b ? '' : (hi ? a > b : a < b) ? 'h' : 'g'
    return [<td key="h" className={w === 'h' ? 'win' : ''}>{f(a)}</td>, <td key="g" className={w === 'g' ? 'win' : ''}>{f(b)}</td>]
  }
  const T = A.status.timings || {}
  const rows = H ? [
    ['Retrieval accuracy (recall@k)', H.kpis.retrieval_accuracy, G.kpis.retrieval_accuracy, pct, true],
    ['Multi-hop accuracy', H.kpis.multi_hop_accuracy, G.kpis.multi_hop_accuracy, pct, true],
    ['nDCG@k', H.kpis.ndcg, G.kpis.ndcg, pct, true],
    ['Complete evidence', H.kpis.complete_evidence == null ? null : +H.kpis.complete_evidence, G.kpis.complete_evidence == null ? null : +G.kpis.complete_evidence, pct, true],
    ['Faithfulness', H.kpis.faithfulness, G.kpis.faithfulness, pct, true],
    ['Answer correct', H.kpis.answer_correct == null ? null : +H.kpis.answer_correct, G.kpis.answer_correct == null ? null : +G.kpis.answer_correct, pct, true],
    ['Citation coverage', H.kpis.citation_coverage, G.kpis.citation_coverage, pct, true],
    ['Answer completeness', H.kpis.completeness, G.kpis.completeness, pct, true],
    ['Citation validity', H.kpis.citation_validity, G.kpis.citation_validity, pct, true],
    ['Latency', H.kpis.latency_ms, G.kpis.latency_ms, ms, false],
    ['Slowest stage', H.kpis.bottleneck_stage, G.kpis.bottleneck_stage, (v: any) => v ?? '—', false],
    ['Context chunks', H.kpis.context_chunks, G.kpis.context_chunks, String, false],
    ['LLM calls', H.kpis.llm_calls, G.kpis.llm_calls, String, false],
  ] as any[] : []
  const chart = H ? [['Retrieval', 'retrieval_accuracy'], ['Multi-hop', 'multi_hop_accuracy'], ['Faithfulness', 'faithfulness'], ['Completeness', 'completeness']].map(([n, k]) => ({ name: n, Hybrid: Math.round((H.kpis[k] ?? 0) * 100), Graph: Math.round((G.kpis[k] ?? 0) * 100) })) : []
  const stages = H ? [...new Set([...Object.keys(H.kpis.stage_ms), ...Object.keys(G.kpis.stage_ms)])].map(s => ({ name: s, Hybrid: Math.round(H.kpis.stage_ms[s] ?? 0), Graph: Math.round(G.kpis.stage_ms[s] ?? 0) })) : []
  const ax = { stroke: 'var(--muted)', fontSize: 12 }
  return (
    <>
      <h1 className="serif">Hybrid vs. Graph, head to head.</h1>
      <p className="lede">The same question runs through both pipelines at once, with identical data, guardrail and hyperparameters.</p>
      <div className="card">
        <div className="row"><select value={bid} onChange={e => pick(e.target.value)} style={{ maxWidth: 420 }}><option value="">Custom question</option>{qs.map(x => <option key={x.id} value={x.id}>[{x.category}] {x.question.slice(0, 70)}</option>)}</select>
          <select value={A.area} onChange={e => A.setArea(e.target.value)}>{Object.entries(A.status.areas || {}).map(([k, v]) => <option key={k} value={k}>{v as string}</option>)}</select></div>
        <div className="cmdbar" style={{ position: 'static' }}><input value={q} onChange={e => { setQ(e.target.value); setBid('') }} onKeyDown={e => e.key === 'Enter' && run()} />
          <button className="btn primary" style={{ borderRadius: 999 }} disabled={busy} onClick={run}>{busy ? <span className="spin" /> : 'Run on both'}</button></div>
        {err && <div className="err">{err}</div>}
      </div>
      {H && <div className="grid" style={{ marginTop: 16 }}>
        <div className="grid g2">{[['Hybrid RAG', H, 'var(--c-hybrid)'], ['Graph RAG', G, 'var(--c-graph)']].map(([n, r, c]: any) =>
          <div className="card" key={n}><h3><span className="dot" style={{ background: c }} />{n}</h3><Answer text={r.answer} />
            <div style={{ marginTop: 8 }}>{r.context.map((x: any) => <span key={x.id} className="cite" title={x.text}>{x.section}</span>)}</div>
            {r.subgraph && <div className="chip">subgraph: {r.subgraph.nodes.length} nodes · {r.subgraph.edges.length} edges</div>}</div>)}</div>
        <div className="card"><h3>Side by side{res.benchmark ? '' : ' (no gold labels for custom question: pick a benchmark question for accuracy scores)'}</h3>
          <table className="t"><thead><tr><th>Dimension</th><th>Hybrid RAG</th><th>Graph RAG</th></tr></thead>
            <tbody>{rows.map(([n, a, b, f, hi]: any) => <tr key={n}><td>{n}</td>{cell(a, b, f, hi)}</tr>)}</tbody></table></div>
        <div className="grid g2">
          <div className="card"><h3>Quality (%)</h3><ResponsiveContainer height={240}><BarChart data={chart}><CartesianGrid stroke="var(--line)" vertical={false} /><XAxis dataKey="name" {...ax} /><YAxis domain={[0, 100]} {...ax} /><Tooltip /><Legend /><Bar dataKey="Hybrid" fill="var(--c-hybrid)" radius={[6, 6, 0, 0]} /><Bar dataKey="Graph" fill="var(--c-graph)" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer></div>
          <div className="card"><h3>Stage latency (ms)</h3><ResponsiveContainer height={240}><BarChart data={stages}><CartesianGrid stroke="var(--line)" vertical={false} /><XAxis dataKey="name" {...ax} interval={0} angle={-25} textAnchor="end" height={60} /><YAxis {...ax} /><Tooltip /><Legend verticalAlign="top" /><Bar dataKey="Hybrid" fill="var(--c-hybrid)" radius={[6, 6, 0, 0]} /><Bar dataKey="Graph" fill="var(--c-graph)" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer></div>
        </div>
      </div>}
      <div className="card" style={{ marginTop: 16 }}><h3>Ingestion & indexing overhead</h3>
        <table className="t"><tbody><tr><td>Hybrid indexing (chunk + BM25 + embeddings)</td><td>{T.hybrid_index_s != null ? ms(T.hybrid_index_s * 1000) : '—'}</td></tr>
          <tr><td>Graph RAG indexing (+ entity/relation extraction)</td><td>{T.graph_total_s != null ? ms(T.graph_total_s * 1000) : '—'}</td></tr>
          <tr><td>Graph build alone</td><td>{T.graph_build_s != null ? ms(T.graph_build_s * 1000) : '—'}</td></tr></tbody></table></div>
      <div className="card" style={{ marginTop: 16 }}><h3>Benchmark suite</h3><div className="row"><span>Repeats per query</span>
        <input type="number" min={1} max={20} value={rep} onChange={e => setRep(+e.target.value)} style={{ width: 70, padding: 6, borderRadius: 10, border: '1px solid var(--line)', background: 'var(--surface-solid)' }} />
        <button className="btn primary" disabled={busy} onClick={bench}>{busy ? <span className="spin" /> : 'Run all benchmark questions'}</button></div></div>
      <BenchSummary b={A.bench} />
    </>
  )
}
