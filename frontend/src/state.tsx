import { createContext, useContext, useEffect, useMemo, useState, type ReactNode } from 'react'
import { api } from './api'

export const DEFAULT_HYPER = { chunk_size: 500, top_k: 5, rrf_k: 60, hop_depth: 2, dense_weight: 1.0 }
export type Hyper = typeof DEFAULT_HYPER

interface Ctx {
  theme: 'light' | 'dark'; toggleTheme: () => void
  status: any; refreshStatus: () => Promise<void>
  area: string; setArea: (a: string) => void
  mode: 'hybrid' | 'graph'; setMode: (m: 'hybrid' | 'graph') => void
  hyper: Hyper; setHyper: (h: Hyper) => void
  disabled: string[]; setDisabled: (d: string[]) => void          // workflow nodes bypassed, per mode
  inactiveNodes: Set<string>; setInactiveNodes: (s: Set<string>) => void  // KG nodes deselected
  inactiveEdges: Set<string>; setInactiveEdges: (s: Set<string>) => void
  graph: any; refreshGraph: () => Promise<void>
  last: Record<string, any>; setLast: (m: string, r: any) => void
  bench: any; setBench: (b: any) => void
  queryBody: (query: string, extra?: any) => any
}
const C = createContext<Ctx>(null as any)
export const useApp = () => useContext(C)

export function Provider({ children }: { children: ReactNode }) {
  const [theme, setTheme] = useState<'light' | 'dark'>(() => (new URLSearchParams(location.search).get('theme') as any) || (localStorage.getItem('theme') as any) || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'))
  useEffect(() => { document.documentElement.dataset.theme = theme; localStorage.setItem('theme', theme) }, [theme])
  const [status, setStatus] = useState<any>({})
  const [area, setArea] = useState('clinical')
  const [mode, setMode] = useState<'hybrid' | 'graph'>('hybrid')
  const [hyper, setHyper] = useState<Hyper>(DEFAULT_HYPER)
  const [disabled, setDisabled] = useState<string[]>([])
  const [inactiveNodes, setInactiveNodes] = useState<Set<string>>(new Set())
  const [inactiveEdges, setInactiveEdges] = useState<Set<string>>(new Set())
  const [graph, setGraph] = useState<any>({ nodes: [], links: [] })
  const [last, setL] = useState<Record<string, any>>({})
  const [bench, setBench] = useState<any>(null)
  const refreshStatus = async () => { const s = await api.status(); setStatus(s) }
  const refreshGraph = async () => { setGraph(await api.graph()); setInactiveNodes(new Set()); setInactiveEdges(new Set()) }
  useEffect(() => { refreshStatus().catch(() => {}); refreshGraph().catch(() => {}) }, [])
  const queryBody = (query: string, extra: any = {}) => {
    const hasF = inactiveNodes.size > 0 || inactiveEdges.size > 0
    return {
      query, area, hyper, disabled, ...extra,
      active_nodes: hasF ? graph.nodes.map((n: any) => n.id).filter((id: string) => !inactiveNodes.has(id)) : null,
      active_edges: hasF ? graph.links.map((l: any) => l.id).filter((id: string) => !inactiveEdges.has(id)) : null,
    }
  }
  const v = useMemo(() => ({
    theme, toggleTheme: () => setTheme(t => (t === 'light' ? 'dark' : 'light')), status, refreshStatus, area, setArea, mode, setMode,
    hyper, setHyper, disabled, setDisabled, inactiveNodes, setInactiveNodes, inactiveEdges, setInactiveEdges, graph, refreshGraph,
    last, setLast: (m: string, r: any) => setL(p => ({ ...p, [m]: r })), bench, setBench, queryBody,
  }), [theme, status, area, mode, hyper, disabled, inactiveNodes, inactiveEdges, graph, last, bench])
  return <C.Provider value={v as any}>{children}</C.Provider>
}
