import { Component, type ReactNode } from 'react'

export default class ErrorBoundary extends Component<{ children: ReactNode; label?: string }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) { return { err } }
  componentDidCatch(err: Error) { console.error('Tab crashed:', err) }
  render() {
    if (!this.state.err) return this.props.children
    return (
      <div className="card" role="alert">
        <h3>Something went wrong{this.props.label ? ` in ${this.props.label}` : ''}</h3>
        <p className="err">{this.state.err.message}</p>
        <pre style={{ whiteSpace: 'pre-wrap', fontSize: 12, color: 'var(--muted)', maxHeight: 200, overflow: 'auto' }}>{this.state.err.stack?.split('\n').slice(0, 6).join('\n')}</pre>
        <button className="btn primary" onClick={() => this.setState({ err: null })}>Try again</button>
      </div>
    )
  }
}
