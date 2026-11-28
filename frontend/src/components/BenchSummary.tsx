import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { ms, pct } from '../api'

const ax = { stroke: 'var(--muted)', fontSize: 12 }
export default function BenchSummary({ b }: { b: any }) {
  if (!b) return null
  const H = b.hybrid, G = b.graph
  const win = (a: number, c: number, hi = true) => (a == null || c == null || a === c ? '' : (hi ? a > c : a < c) ? 'hy' : 'gr')
  const rows: [string, any, any, (v: any) => string, boolean][] = [
    ['Overall accuracy', H.overall_accuracy, G.overall_accuracy, pct, true],
    ['Retrieval accuracy (recall)', H.retrieval_accuracy, G.retrieval_accuracy, pct, true],
    ['nDCG@k (ranking quality)', H.ndcg, G.ndcg, pct, true], ['MRR', H.mrr, G.mrr, pct, true], ['Precision@k', H.precision, G.precision, pct, true],
    ['Hit@1 (gold evidence ranked first)', H.hit_at_1, G.hit_at_1, pct, true],
    ['Complete evidence (all gold sections found)', H.complete_evidence_rate, G.complete_evidence_rate, pct, true],
    ['Answer correctness', H.answer_correct_rate, G.answer_correct_rate, pct, true],
    ['Citation coverage (lines cited)', H.citation_coverage, G.citation_coverage, pct, true], ['Citation validity', H.citation_validity, G.citation_validity, pct, true],
    ['Queries within 5s (SLO)', H.slo.within_5s, G.slo.within_5s, pct, true], ['Queries within 10s (SLO)', H.slo.within_10s, G.slo.within_10s, pct, true],
    ['Multi-hop accuracy', H.multi_hop_accuracy, G.multi_hop_accuracy, pct, true],
    ['Faithfulness', H.faithfulness, G.faithfulness, pct, true],
    ['Answer completeness', H.completeness, G.completeness, pct, true],
    ['Single-hop overall', H.per_category.single_hop.overall, G.per_category.single_hop.overall, pct, true],
    ['Multi-hop overall', H.per_category.multi_hop.overall, G.per_category.multi_hop.overall, pct, true],
    ['Latency p50', H.latency.p50, G.latency.p50, ms, false], ['Latency p90', H.latency.p90, G.latency.p90, ms, false],
    ['Latency p95', H.latency.p95, G.latency.p95, ms, false], ['Latency p99', H.latency.p99, G.latency.p99, ms, false],
    ['Latency mean ± std', H.latency.mean, G.latency.mean, ms, false],
    ['Throughput (queries/min)', H.throughput_qpm, G.throughput_qpm, (v: number) => v.toFixed(1), true],
    ['LLM calls / query', H.cost.llm_calls, G.cost.llm_calls, (v: number) => v.toFixed(1), false],
    ['Tokens in / query', H.cost.tokens_in, G.cost.tokens_in, (v: number) => Math.round(v).toString(), false],
    ['Hallucination rate', H.reliability.hallucination_rate, G.reliability.hallucination_rate, pct, false],
    ['Refusal rate', H.reliability.refusal_rate, G.reliability.refusal_rate, pct, false],
    ['Empty-retrieval rate', H.reliability.empty_retrieval_rate, G.reliability.empty_retrieval_rate, pct, false],
  ]
  const cat = ['single_hop', 'multi_hop'].map(c => ({ name: c === 'single_hop' ? 'Single-hop' : 'Multi-hop', Hybrid: Math.round((H.per_category[c].overall ?? 0) * 100), Graph: Math.round((G.per_category[c].overall ?? 0) * 100) }))
  const stages = [...new Set([...Object.keys(H.stage_latency), ...Object.keys(G.stage_latency)])]
  const st = stages.map(s => ({ name: s, Hybrid: Math.round(H.stage_latency[s]?.p50 ?? 0), Graph: Math.round(G.stage_latency[s]?.p50 ?? 0) }))
  const bins = (xs: number[], lo: number, hi: number, n = 8) => { const a = Array(n).fill(0); xs.forEach(x => a[Math.min(n - 1, Math.floor(((x - lo) / (hi - lo || 1)) * n))]++); return a }
  const all = [...H.latency_samples, ...G.latency_samples], lo = Math.min(...all), hi = Math.max(...all)
  const hb = bins(H.latency_samples, lo, hi), gb = bins(G.latency_samples, lo, hi)
  const hist = hb.map((v, i) => ({ name: ms(lo + ((hi - lo) / 8) * i), Hybrid: v, Graph: gb[i] }))
  const C = b.comparison, d = C?.mean_diff_overall
  const ci = (x: number[] | null | undefined) => (x ? `${(x[0] * 100).toFixed(0)}% to ${(x[1] * 100).toFixed(0)}%` : 'n/a')
  return (
    <div className="grid" style={{ marginTop: 16 }}>
      {C && <div className="card"><h3>Is the difference real? (paired, {C.n} questions)</h3>
        <div className="row"><span className={'pill ' + (C.significant ? 'ok' : 'warn')}>{C.significant ? 'Statistically clear' : 'Not statistically clear'}</span>
          <span>Mean overall difference (Graph − Hybrid): <b>{d == null ? '—' : `${d >= 0 ? '+' : ''}${(d * 100).toFixed(1)} pts`}</b> · 95% CI {ci(C.ci95)}</span></div>
        <div className="row" style={{ marginTop: 6 }}><span className="chip">Graph wins {C.wins.graph}</span><span className="chip">Hybrid wins {C.wins.hybrid}</span><span className="chip">Ties {C.wins.tie}</span>
          {Object.entries(C.by_category).map(([k, v]: any) => <span key={k} className="chip">{k}: {v.mean_diff >= 0 ? '+' : ''}{(v.mean_diff * 100).toFixed(1)} pts (n={v.n})</span>)}</div>
        <p style={{ color: 'var(--muted)', margin: '8px 0 0' }}>{C.significant ? 'The 95% interval excludes zero.' : 'The interval includes zero, so with this many questions the gap could be chance. Add benchmark questions before drawing conclusions.'}</p></div>}
      <div className="card"><h3>Benchmark · {H.rows.length} questions × {H.latency_samples.length / H.rows.length} runs</h3>
        <table className="t"><thead><tr><th>Metric</th><th><span className="dot" style={{ background: 'var(--c-hybrid)' }} />Hybrid RAG</th><th><span className="dot" style={{ background: 'var(--c-graph)' }} />Graph RAG</th></tr></thead>
          <tbody>{rows.map(([n, a, c, f, hi]) => { const w = win(a, c, hi); return <tr key={n}><td>{n}</td><td className={w === 'hy' ? 'win' : ''}>{f(a)}</td><td className={w === 'gr' ? 'win' : ''}>{f(c)}</td></tr> })}</tbody></table>
      </div>
      <div className="grid g3">
        <div className="card"><h3>Accuracy by category (%)</h3><ResponsiveContainer height={220}><BarChart data={cat}><CartesianGrid stroke="var(--line)" vertical={false} /><XAxis dataKey="name" {...ax} /><YAxis domain={[0, 100]} {...ax} /><Tooltip /><Legend /><Bar dataKey="Hybrid" fill="var(--c-hybrid)" radius={[6, 6, 0, 0]} /><Bar dataKey="Graph" fill="var(--c-graph)" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer></div>
        <div className="card"><h3>Median stage latency (ms)</h3><ResponsiveContainer height={220}><BarChart data={st}><CartesianGrid stroke="var(--line)" vertical={false} /><XAxis dataKey="name" {...ax} interval={0} angle={-25} textAnchor="end" height={60} /><YAxis {...ax} /><Tooltip /><Legend verticalAlign="top" /><Bar dataKey="Hybrid" fill="var(--c-hybrid)" radius={[6, 6, 0, 0]} /><Bar dataKey="Graph" fill="var(--c-graph)" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer></div>
        <div className="card"><h3>Latency distribution</h3><ResponsiveContainer height={220}><BarChart data={hist}><CartesianGrid stroke="var(--line)" vertical={false} /><XAxis dataKey="name" {...ax} /><YAxis allowDecimals={false} {...ax} /><Tooltip /><Legend /><Bar dataKey="Hybrid" fill="var(--c-hybrid)" radius={[6, 6, 0, 0]} /><Bar dataKey="Graph" fill="var(--c-graph)" radius={[6, 6, 0, 0]} /></BarChart></ResponsiveContainer></div>
      </div>
    </div>
  )
}
