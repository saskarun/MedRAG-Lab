async function j(r: Response) {
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m } catch {} throw new Error(m) }
  return r.json()
}
// Optional API key (needed only when the server sets APP_API_KEY and you're not on localhost): localStorage.setItem('apiKey', '...')
const auth = (): Record<string, string> => { const k = localStorage.getItem('apiKey'); return k ? { 'x-api-key': k } : {} }
const post = (u: string, b?: any) => fetch(u, { method: 'POST', headers: { 'content-type': 'application/json', ...auth() }, body: JSON.stringify(b ?? {}) }).then(j)
export const api = {
  status: () => fetch('/api/status').then(j),
  sample: () => post('/api/ingest/sample'),
  upload: (files: File[]) => { const f = new FormData(); files.forEach(x => f.append('files', x)); return fetch('/api/ingest', { method: 'POST', headers: auth(), body: f }).then(j) },
  reindex: (hyper: any) => post('/api/reindex', { hyper }),
  clear: () => fetch('/api/corpus', { method: 'DELETE', headers: auth() }).then(j),
  graph: () => fetch('/api/graph').then(j),
  workflow: () => fetch('/api/workflow').then(j),
  questions: () => fetch('/api/benchmark/questions').then(j),
  query: (b: any) => post('/api/query', b),
  compare: (b: any) => post('/api/compare', b),
  benchmark: (b: any) => post('/api/benchmark', b),
}
/** POST + Server-Sent Events. Calls onEvent for each event; resolves with the final result. */
export async function queryStream(body: any, onEvent: (e: any) => void, signal?: AbortSignal) {
  const r = await fetch('/api/query/stream', { method: 'POST', headers: { 'content-type': 'application/json', ...auth() }, body: JSON.stringify(body), signal })
  if (!r.ok) { let m = r.statusText; try { m = (await r.json()).detail || m } catch {} throw new Error(m) }
  const rd = r.body!.getReader(), dec = new TextDecoder()
  let buf = '', final: any = null
  for (;;) {
    const { done, value } = await rd.read()
    if (done) break
    buf += dec.decode(value, { stream: true })
    let i
    while ((i = buf.indexOf('\n\n')) >= 0) {
      const chunk = buf.slice(0, i); buf = buf.slice(i + 2)
      if (!chunk.startsWith('data:')) continue
      const e = JSON.parse(chunk.slice(5))
      if (e.type === 'error') throw new Error(e.message)
      if (e.type === 'final') final = e.result
      onEvent(e)
    }
  }
  if (!final) throw new Error('Stream ended before the final result')
  return final
}
export const pct = (v: number | null | undefined) => (v == null ? '—' : `${Math.round(v * 100)}%`)
export const ms = (v: number | null | undefined) => (v == null ? '—' : v >= 1000 ? `${(v / 1000).toFixed(2)}s` : `${Math.round(v)}ms`)
