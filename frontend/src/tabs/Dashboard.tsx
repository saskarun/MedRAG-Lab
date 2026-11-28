import { useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, ms, pct } from '../api'
import { useApp } from '../state'
import Gauge from '../components/Gauge'
import BenchSummary from '../components/BenchSummary'

const SL = [
  { k: 'chunk_size', label: 'Chunk size (words)', min: 100, max: 1200, step: 50, note: 'Both · needs re-index' },
  { k: 'top_k', label: 'Top-k retrieved', min: 1, max: 15, step: 1, note: 'Both' },
  { k: 'rrf_k', label: 'RRF constant k', min: 10, max: 100, step: 5, note: 'Hybrid' },
  { k: 'hop_depth', label: 'Graph hop depth', min: 1, max: 3, step: 1, note: 'Graph' },
] as const

export default function Dashboard() {
  const A = useApp()
  const [qs, setQs] = useState<any[]>([])
  const [qid, setQid] = useState('q8'); const [busy, setBusy] = useState(false); const [err, setErr] = useState(''); const [rep, setRep] = useState(3)
  useEffect(() => { api.questions().then(setQs) }, [])
  const r = A.last[A.mode]; const k = r?.kpis
  const run = async () => {
    const q = qs.find(x => x.id === qid); if (!q) return
    setBusy(true); setErr('')
    try { const res = await api.query(A.queryBody(q.question, { mode: A.mode, area: q.practice_area, benchmark_id: q.id })); A.setLast(A.mode, res) } catch (e: any) { setErr(e.message) }
    setBusy(false)
  }
  const reindex = async () => { setBusy(true); setErr(''); try { await api.reindex(A.hyper); await A.refreshStatus(); await A.refreshGraph() } catch (e: any) { setErr(e.message) } setBusy(false) }
  const bench = async () => { setBusy(true); setErr(''); try { A.setBench(await api.benchmark({ hyper: A.hyper, repeats: rep })) } catch (e: any) { setErr(e.message) } setBusy(false) }
  const stage = Object.entries(k?.stage_ms || {}).map(([name, v]) => ({ name, ms: Math.round(v as number) }))
  const lat = k?.latency_ms
  const chunkChanged = A.status.hyper && A.status.hyper.chunk_size !== A.hyper.chunk_size
  return (
    <>
      <h1 className="serif">Tune it. Watch it respond.</h1>
      <p className="lede">Adjust the four hyperparameters, run a benchmark question, and read the live KPIs for the active mode. Gold-evidence metrics need a benchmark question.</p>
      <div className="grid side">
        <div className="card">
          <h3>Hyperparameters</h3>
          {SL.map(s => <div key={s.k} style={{ marginBottom: 14 }}>
            <div className="kv" style={{ padding: 0 }}><span>{s.label} <span className="chip">{s.note}</span></span><b>{(A.hyper as any)[s.k]}</b></div>
            <input type="range" min={s.min} max={s.max} step={s.step} value={(A.hyper as any)[s.k]} onChange={e => A.setHyper({ ...A.hyper, [s.k]: +e.target.value })} />
          </div>)}
          <div className="kv" style={{ padding: 0 }}><span>Dense weight in RRF <span className="chip">Hybrid</span></span><b>{A.hyper.dense_weight.toFixed(1)}</b></div>
          <input type="range" min={0} max={3} step={0.1} value={A.hyper.dense_weight} onChange={e => A.setHyper({ ...A.hyper, dense_weight: +e.target.value })} />
          {chunkChanged && <button className="btn primary" style={{ width: '100%', marginTop: 12 }} disabled={busy} onClick={reindex}>Apply chunk size & re-index</button>}
          <h3 style={{ marginTop: 18 }}>Run a benchmark question</h3>
          <div className="seg" style={{ marginBottom: 8 }}><button className={A.mode === 'hybrid' ? 'on' : ''} onClick={() => A.setMode('hybrid')}>Hybrid</button><button className={A.mode === 'graph' ? 'on' : ''} onClick={() => A.setMode('graph')}>Graph</button></div>
          <select style={{ width: '100%' }} value={qid} onChange={e => setQid(e.target.value)}>{qs.map(q => <option key={q.id} value={q.id}>[{q.category}] {q.question.slice(0, 60)}…</option>)}</select>
          <button className="btn primary" style={{ width: '100%', marginTop: 8 }} disabled={busy} onClick={run}>{busy ? <span className="spin" /> : 'Run & measure'}</button>
          {err && <div className="err">{err}</div>}
        </div>
        <div className="grid" style={{ alignContent: 'start' }}>
          <div className="card"><h3>Live KPIs · {A.mode === 'hybrid' ? 'Hybrid RAG' : 'Graph RAG'}</h3>
            {k && k.retrieval_accuracy == null && <p style={{ color: 'var(--warn)', margin: '0 0 10px' }}>Retrieval and multi-hop accuracy are blank because the last question isn't a benchmark question, so there is no known right answer to score against. Use "Run & measure" on the left, or pick a benchmark question in the chat.</p>}
            <div className="grid g4">
              <Gauge label="Retrieval accuracy" value={k?.retrieval_accuracy} display={pct(k?.retrieval_accuracy)} sub={k ? `precision ${pct(k.precision)} · MRR ${k.mrr?.toFixed(2) ?? '—'}` : ''} />
              <Gauge label="Multi-hop accuracy" value={k?.multi_hop_accuracy} display={pct(k?.multi_hop_accuracy)} />
              <Gauge label="Faithfulness" value={k?.faithfulness} display={pct(k?.faithfulness)} sub={k ? `${k.judge} judge · cites ${pct(k.citation_validity)} valid` : ''} />
              <Gauge label="Latency" value={lat == null ? null : 1 - Math.min(lat / 20000, 1)} display={ms(lat)} color="var(--c-graph)" sub="gauge fuller = faster (cap 20s)" />
            </div>
          </div>
          <div className="card"><h3>Stage-by-stage latency</h3>
            {stage.length ? <ResponsiveContainer height={Math.max(200, stage.length * 34)}><BarChart data={stage} layout="vertical" margin={{ left: 30 }}>
              <CartesianGrid stroke="var(--line)" horizontal={false} /><XAxis type="number" stroke="var(--muted)" fontSize={12} unit="ms" /><YAxis type="category" dataKey="name" stroke="var(--muted)" fontSize={12} width={110} /><Tooltip />
              <Bar dataKey="ms" radius={[0, 6, 6, 0]}>{stage.map(s => <Cell key={s.name} fill={A.mode === 'hybrid' ? 'var(--c-hybrid)' : 'var(--c-graph)'} />)}</Bar></BarChart></ResponsiveContainer>
              : <p style={{ color: 'var(--muted)' }}>Run a query to see the breakdown.</p>}
            {k && <div className="row" style={{ marginTop: 8 }}>
              {([['nDCG', pct(k.ndcg)], ['Hit@1', k.hit_at_1 == null ? '—' : k.hit_at_1 ? 'yes' : 'no'], ['Complete evidence', k.complete_evidence == null ? '—' : k.complete_evidence ? 'yes' : 'no'],
                ['Answer correct', k.answer_correct == null ? '—' : k.answer_correct ? 'yes' : 'no'], ['Citation coverage', pct(k.citation_coverage)], ['Invalid citations', String(k.invalid_citations)],
                ['Time to first token', k.ttft_ms != null ? ms(k.ttft_ms) : '—'], ['Bottleneck', k.bottleneck_stage ? `${k.bottleneck_stage} (${pct(k.bottleneck_share)})` : '—'],
                ['Seeds', k.seed_count ?? '—'], ['Subgraph', k.subgraph_nodes != null ? `${k.subgraph_nodes}n / ${k.subgraph_edges}e` : '—'], ['Graph-sourced context', pct(k.graph_chunk_share)],
                ['BM25/dense agreement', pct(k.retrieval_agreement)], ['Est. cost', k.est_cost_usd != null ? `$${k.est_cost_usd.toFixed(4)}` : '—']] as [string, any][])
                .filter(([, v]) => v !== '—').map(([n, v]) => <span key={n} className="chip">{n}: <b>{v}</b></span>)}</div>}
            {k && <div className="row"><span className="chip">{k.context_chunks} chunks · {k.context_tokens} words</span><span className="chip">{k.llm_calls} LLM calls</span><span className="chip">completeness {pct(k.completeness)}</span></div>}
          </div>
          <div className="card"><h3>Full benchmark (percentiles, aggregate accuracy)</h3>
            <div className="row"><span>Repeats per query</span><input type="number" min={1} max={20} value={rep} onChange={e => setRep(+e.target.value)} style={{ width: 70, padding: 6, borderRadius: 10, border: '1px solid var(--line)', background: 'var(--surface-solid)' }} />
              <button className="btn primary" disabled={busy} onClick={bench}>{busy ? <span className="spin" /> : 'Run benchmark (both modes)'}</button></div>
          </div>
        </div>
      </div>
      <BenchSummary b={A.bench} />
    </>
  )
}
