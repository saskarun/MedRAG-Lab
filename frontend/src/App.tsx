import { useState } from 'react'
import { MessageSquare, Orbit, Workflow, Gauge as GaugeI, Scale, Sun, Moon } from 'lucide-react'
import { Provider, useApp } from './state'
import Chat from './tabs/Chat'
import Graph3D from './tabs/Graph3D'
import WorkflowTab from './tabs/WorkflowTab'
import Dashboard from './tabs/Dashboard'
import Compare from './tabs/Compare'
import ErrorBoundary from './components/ErrorBoundary'

const TABS = [
  { id: 'chat', label: 'Ingest & Chat', icon: MessageSquare, C: Chat },
  { id: 'graph', label: 'Knowledge Graph', icon: Orbit, C: Graph3D },
  { id: 'flow', label: 'Workflow', icon: Workflow, C: WorkflowTab },
  { id: 'kpi', label: 'Hyperparameters & KPIs', icon: GaugeI, C: Dashboard },
  { id: 'cmp', label: 'Compare', icon: Scale, C: Compare },
]

function Shell() {
  const [tab, setTab] = useState(() => location.hash.slice(1) || 'chat')
  const { theme, toggleTheme, status } = useApp()
  const Active = TABS.find(t => t.id === tab)!.C
  return (
    <div className="app"><div className="shell">
      <nav className="topbar">
        <div className="brand serif">Med<i>RAG</i> Lab</div>
        <div className="tabs" role="tablist">
          {TABS.map(t => <button key={t.id} role="tab" aria-selected={tab === t.id} className={'tab' + (tab === t.id ? ' on' : '')} onClick={() => setTab(t.id)}><t.icon size={15} />{t.label}</button>)}
        </div>
        <span className={'pill ' + (status.llm ? 'ok' : 'warn')} title={status.model}>{status.llm ? 'LLM connected' : 'Offline mode'}</span>
        <button className="icon-btn" onClick={toggleTheme} aria-label="Toggle light/dark mode" title="Toggle theme">{theme === 'light' ? <Moon size={16} /> : <Sun size={16} />}</button>
      </nav>
      <div className="page" key={tab}><ErrorBoundary key={tab} label={TABS.find(t => t.id === tab)!.label}><Active /></ErrorBoundary></div>
    </div></div>
  )
}
export default function App() { return <Provider><Shell /></Provider> }
