import React, { useState, useEffect, useCallback } from 'react'
import ClipPreview from './ClipPreview.jsx'
import { LABEL_COLOR as BASE_COLOR, LABEL_NAME } from '../labels.js'

const fmtDate = (iso) =>
  new Date(iso).toLocaleString([], { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' })

export default function HighlightsManager() {
  const [items, setItems]   = useState([])
  const [failed, setFailed] = useState(false)
  const [saveError, setSaveError] = useState(null)
  const [confirming, setConfirming] = useState(null)
  const [loading, setLoading] = useState(true)
  const [busy, setBusy]     = useState(null) // filename currently toggling

  const load = useCallback(async () => {
    setLoading(true)
    setFailed(false)
    try {
      const res = await fetch('/api/highlights')
      if (!res.ok) throw new Error()
      const { highlights } = await res.json()
      setItems(highlights || [])
    } catch {
      setFailed(true)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { load() }, [load])

  const toggle = async (item) => {
    const next = !item.hidden
    setBusy(item.filename)
    setSaveError(null)
    try {
      const res = await fetch(`/api/highlights/${item.filename}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ hidden: next }),
      })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      setItems(prev => prev.map(i => i.filename === item.filename ? { ...i, hidden: next } : i))
      setConfirming(null)
    } catch {
      setSaveError(item.filename)
    } finally {
      setBusy(null)
    }
  }

  const shownCount  = items.filter(i => !i.hidden).length
  const hiddenCount = items.length - shownCount

  return (
    <div className="hl">
      <div className="hl-head">
        <div>
          <h1 className="hl-title">Homepage highlights</h1>
          <p className="hl-sub">Clips start private. Watch the full recording for people or personal details before sharing it on the public homepage.</p>
        </div>
        <a className="camera-btn" href="/?preview" target="_blank" rel="noreferrer">Preview homepage</a>
        {!failed && !loading && <div className="hl-stats" role="status">
          <span className="hl-stat hl-stat-shown">{shownCount} public</span>
          <span className="hl-stat hl-stat-hidden">{hiddenCount} private</span>
        </div>}
      </div>

      {loading && <div className="hl-empty">Loading…</div>}

      {failed && <p role="alert">Couldn’t load highlights. <button className="camera-btn" onClick={load}>Retry</button></p>}
      {!failed && !loading && items.length === 0 && (
        <div className="hl-empty">
          <p>No highlight clips yet.</p>
          <p className="hl-empty-sub">
            Label clips in Label Studio to see them here. Resting and out-of-view clips stay private.
          </p>
        </div>
      )}

      {!loading && items.length > 0 && (
        <div className="hl-grid">
          {items.map(item => {
            const color = BASE_COLOR[item.label] ?? 'var(--text-muted)'
            return (
              <div key={item.filename} className="hl-card">
                <div className="hl-meta">
                  <span style={{ color }}>{LABEL_NAME[item.label] ?? item.label}</span>
                  <span className={item.hidden ? 'hl-private' : 'hl-public'}>{item.hidden ? 'Private' : 'Public'}</span>
                </div>
                <ClipPreview filename={item.filename} controls />
                {confirming === item.filename ? (
                  <>
                    <p>Anyone who visits the homepage can watch this recording.</p>
                    <div className="hl-meta">
                      <button className="camera-btn" disabled={!!busy} onClick={() => setConfirming(null)}>Cancel</button>
                      <button className="camera-btn" disabled={!!busy} onClick={() => toggle(item)}>
                        {busy === item.filename ? 'Publishing…' : 'Publish clip'}
                      </button>
                    </div>
                  </>
                ) : (
                  <div className="hl-meta">
                    <time dateTime={item.createdAt}>{fmtDate(item.createdAt)}</time>
                    <button className="camera-btn" disabled={!!busy}
                      onClick={() => item.hidden ? setConfirming(item.filename) : toggle(item)}>
                      {item.hidden ? 'Make public' : busy === item.filename ? 'Hiding…' : 'Make private'}
                    </button>
                  </div>
                )}
                {saveError === item.filename && <p role="alert">Couldn’t confirm visibility. Refresh to check before trying again.</p>}
              </div>
            )
          })}
        </div>
      )}

      <style>{`
        .hl {
          width: min(92%, 1480px);
          margin: 24px auto;
          font: 14px/1.6 var(--ui);
        }
        .hl-head, .hl-meta, .hl-stats {
          display: flex;
          justify-content: space-between;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }
        .hl-head { margin-bottom: 20px; gap: 14px; }
        .hl-head a { display: inline-flex; align-items: center; text-decoration: none; }
        .hl-head > div:first-child { margin-right: auto; }
        .hl-title { font: 600 24px var(--font-display); }
        .hl-sub { color: var(--text-secondary); max-width: 580px; margin-top: 8px; }
        .hl-stat { padding: 4px 12px; border-radius: 99px; border: 1px solid var(--border-light); }
        .hl-stat-shown, .hl-public { color: var(--green); }
        .hl-private, .hl-stat-hidden, .hl-meta time, .hl-empty-sub { color: var(--text-muted); }
        .hl-empty, .hl-card {
          padding: 14px;
          border-radius: var(--radius-lg);
          background: var(--bg-surface);
          border: 1px solid var(--border);
        }
        .hl-empty { text-align: center; padding: 36px 14px; }
        .hl-grid {
          display: grid;
          grid-template-columns: repeat(auto-fill, minmax(min(100%, 320px), 1fr));
          align-items: start;
          gap: 16px;
        }
        .hl-card .clip-preview { margin: 10px 0; background: #000; border-radius: var(--radius); overflow: hidden; }
        .hl-card video { display: block; width: 100%; aspect-ratio: 16 / 9; }
        .hl-meta time { font-size: 13px; }
        .hl-card p { margin: 10px 0; }
        .hl-card [role=alert] { color: #f5a89e; }
      `}</style>
    </div>
  )
}
