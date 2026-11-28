import { useEffect, useRef, useState } from 'react'
import { Upload, ArrowUp, FileText } from 'lucide-react'
import { api, queryStream, ms, pct } from '../api'
import { useApp } from '../state'
import Answer from '../components/Answer'

export default function Chat() {
  const A = useApp()
  const [msgs, setMsgs] = useState<any[]>([])
  const [q, setQ] = useState('')
  const [bid, setBid] = useState('')            // benchmark question id (enables gold-evidence scoring)
  const [qs, setQs] = useState<any[]>([])
  useEffect(() => { api.questions().then(setQs).catch(() => {}) }, [])
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState('')
  const [over, setOver] = useState(false)
  const file = useRef<HTMLInputElement>(null)
  const ingested = (A.status.docs || []).length > 0

  const ingest = async (fn: () => Promise<any>) => {
    setBusy(true); setErr('')
    try { await fn(); await A.refreshStatus(); await A.refreshGraph() } catch (e: any) { setErr(e.message) }
    setBusy(false)
  }
  const send = async () => {
    if (!q.trim() || busy) return
    const query = q; setQ(''); setBid(''); setBusy(true); setErr('')
    const mode = A.mode
    // placeholder assistant message that fills in live: stages first, then answer tokens, then the final result
    setMsgs(m => [...m, { u: query }, { live: true, mode, stages: [], text: '' }])
    const patch = (f: (x: any) => any) => setMsgs(m => m.map((x, i) => (i === m.length - 1 ? f(x) : x)))
    try {
      const r = await queryStream(A.queryBody(query, { mode, benchmark_id: bid || null }), e => {
        if (e.type === 'stage') patch(x => ({ ...x, stages: [...x.stages, e] }))
        else if (e.type === 'token') patch(x => ({ ...x, text: x.text + e.text }))
        else if (e.type === 'replace') patch(x => ({ ...x, text: e.text }))
      })
      A.setLast(mode, r)
      patch(() => ({ r }))
    } catch (e: any) { setErr(e.message); setMsgs(m => m.filter((x, i) => !(i === m.length - 1 && x.live))) }
    setBusy(false)
  }
  const T = A.status.timings || {}, S = A.status.stats || {}
  return (
    <>
      <h1 className="serif">Ask your clinical corpus.</h1>
      <p className="lede">Upload protocols, SOPs and policies, pick a practice-area guardrail and a retrieval mode, then ask. Every claim carries an inline source citation.</p>
      <div className="grid side">
        <div className="grid" style={{ alignContent: 'start' }}>
          <div className="card">
            <h3>Documents</h3>
            <div className={'drop' + (over ? ' over' : '')} onClick={() => file.current?.click()}
              onDragOver={e => { e.preventDefault(); setOver(true) }} onDragLeave={() => setOver(false)}
              onDrop={e => { e.preventDefault(); setOver(false); const f = [...e.dataTransfer.files]; f.length && ingest(() => api.upload(f)) }}>
              <Upload size={20} /><div>Drop PDF / DOCX / TXT</div>
            </div>
            <input ref={file} type="file" multiple accept=".pdf,.docx,.txt" hidden onChange={e => { const f = [...(e.target.files || [])]; f.length && ingest(() => api.upload(f)); e.target.value = '' }} />
            <div className="row" style={{ marginTop: 10 }}>
              <button className="btn" disabled={busy} onClick={() => ingest(api.sample)}>Load sample corpus</button>
              {ingested && <button className="btn" disabled={busy} onClick={() => ingest(api.clear)}>Clear</button>}
            </div>
            <div style={{ marginTop: 10 }}>{(A.status.docs || []).map((d: string) => <span key={d} className="chip"><FileText size={10} /> {d}</span>)}</div>
          </div>
          <div className="card">
            <h3>Practice area guardrail</h3>
            <select style={{ width: '100%' }} value={A.area} onChange={e => A.setArea(e.target.value)}>
              {Object.entries(A.status.areas || {}).map(([k, v]) => <option key={k} value={k}>{v as string}</option>)}
            </select>
            <h3 style={{ marginTop: 16 }}>Execution mode</h3>
            <div className="seg"><button className={A.mode === 'hybrid' ? 'on' : ''} onClick={() => A.setMode('hybrid')}>Hybrid RAG</button><button className={A.mode === 'graph' ? 'on' : ''} onClick={() => A.setMode('graph')}>Graph RAG</button></div>
          </div>
          {S.chunks && <div className="card"><h3>Index</h3>
            <div className="kv">Chunks <b>{S.chunks}</b></div>
            <div className="kv">Graph nodes / edges <b>{S.nodes} / {S.edges}</b></div>
            <div className="kv">Hybrid indexing <b>{ms(T.hybrid_index_s * 1000)}</b></div>
            <div className="kv">Graph indexing <b>{ms(T.graph_total_s * 1000)}</b></div>
            <div className="kv">Extractor <b>{S.extractor}</b></div>
          </div>}
        </div>
        <div>
          <div className="card">
            <div className="chat">
              {!msgs.length && <div className="empty"><div className="serif" style={{ fontSize: 26 }}>{ingested ? 'What would you like to verify?' : 'Load documents to begin'}</div><div>e.g. “A patient on warfarin is prescribed fluconazole — how often must INR be checked?”</div></div>}
              {msgs.map((m, i) => m.u ? <div key={i} className="msg-u">{m.u}</div> : m.live ?
                <div key={i} className="msg-a">
                  <div className="row" style={{ marginBottom: 6 }}>
                    <span className="pill">{m.mode === 'hybrid' ? 'Hybrid RAG' : 'Graph RAG'}</span>
                    {m.stages.map((t: any) => <span key={t.node} className={'chip ' + (t.status === 'ran' ? 'stage-ok' : '')}>{t.node} {t.status === 'ran' ? ms(t.ms) : 'bypassed'}</span>)}
                    {!m.text && <span className="spin" />}
                  </div>
                  {m.text ? <Answer text={m.text} /> : <span style={{ color: 'var(--muted)' }}>{m.stages.length ? 'Retrieving and synthesizing…' : 'Starting pipeline…'}</span>}
                  {m.text && <span className="caret" />}
                </div> :
                <div key={i} className="msg-a">
                  <div className="row" style={{ marginBottom: 6 }}>
                    <span className="pill">{m.r.mode === 'hybrid' ? 'Hybrid RAG' : 'Graph RAG'}</span>
                    <span className="chip">{ms(m.r.kpis.latency_ms)}</span><span className="chip">faithfulness {pct(m.r.kpis.faithfulness)}</span>
                    {m.r.benchmark_id ? <span className="pill ok" title="Scored against gold evidence">scored · {m.r.benchmark_id} · recall {pct(m.r.kpis.retrieval_accuracy)}</span>
                      : <span className="chip" title="No gold evidence exists for free-form questions, so retrieval and multi-hop accuracy can't be computed">not scored (not a benchmark question)</span>}
                    {m.r.refusal && <span className="pill warn">guardrail refusal</span>}
                    {m.r.warnings?.map((w: string) => <span key={w} className="pill warn" title={w}>⚠ {w.slice(0, 60)}</span>)}
                    {m.r.kpis.phi_redactions > 0 && <span className="pill warn">{m.r.kpis.phi_redactions} PHI redacted</span>}
                  </div>
                  <Answer text={m.r.answer} />
                  <details style={{ marginTop: 8 }}><summary style={{ cursor: 'pointer', color: 'var(--muted)' }}>{m.r.context.length} retrieved sources</summary>
                    {m.r.context.map((c: any) => <div key={c.id} style={{ marginTop: 6 }}><span className="cite">{c.doc}, {c.section}</span> <span style={{ color: 'var(--muted)', fontSize: 12 }}>{c.text.slice(0, 220)}…</span></div>)}
                  </details>
                </div>)}
              
            </div>
            {err && <div className="err">{err}</div>}
          </div>
          <div className="row" style={{ marginTop: 10 }}>
            <select value={bid} style={{ maxWidth: 520 }} onChange={e => { const x = qs.find(v => v.id === e.target.value); setBid(e.target.value); if (x) { setQ(x.question); A.setArea(x.practice_area) } }}>
              <option value="">Or pick a benchmark question (enables accuracy scoring)…</option>
              {qs.map(x => <option key={x.id} value={x.id}>[{x.category}] {x.question.slice(0, 80)}</option>)}
            </select>
            <span style={{ color: 'var(--muted)', fontSize: 12 }}>Retrieval and multi-hop accuracy need a known right answer, so only benchmark questions are scored.</span>
          </div>
          <div className="cmdbar">
            <input placeholder={ingested ? `Ask using ${A.mode === 'hybrid' ? 'Hybrid' : 'Graph'} RAG…` : 'Load documents first'} value={q} disabled={!ingested}
              onChange={e => { setQ(e.target.value); setBid('') }} onKeyDown={e => e.key === 'Enter' && send()} />
            <button className="go" onClick={send} disabled={busy || !ingested} aria-label="Send">{busy ? <span className="spin" /> : <ArrowUp size={18} />}</button>
          </div>
        </div>
      </div>
    </>
  )
}
