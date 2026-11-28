import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

export default function Answer({ text }: { text: string }) {
  const src = text.replace(/\[Source:\s*([^\]]+)\]/g, (_, s) => '`src:' + s + '`')
  return (
    <div className="md">
      <ReactMarkdown remarkPlugins={[remarkGfm]} components={{
        code: ({ children }: any) => {
          const t = String(children)
          return t.startsWith('src:') ? <span className="cite" title={t.slice(4)}>{t.slice(4)}</span> : <code>{t}</code>
        },
      }}>{src}</ReactMarkdown>
    </div>
  )
}
