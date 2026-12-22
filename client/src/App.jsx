import React, { useEffect, useRef, useState } from 'react'
import ActivityLog from './components/ActivityLog.jsx'
import RecordingGallery from './components/RecordingGallery.jsx'
import LabelingStudio from './components/LabelingStudio.jsx'
import DemoView from './components/DemoView.jsx'
import AgentFeed from './components/AgentFeed.jsx'
import HighlightsManager from './components/HighlightsManager.jsx'
import TrainingStudio from './components/TrainingStudio.jsx'
import ClippingPanel from './components/ClippingPanel.jsx'

const tabs = { camera: 'Camera', label: 'Label Studio', highlights: 'Highlights', train: 'Training' }

export default function App() {
  const [authed, setAuthed] = useState(null)
  useEffect(() => {
    fetch('/api/auth/check')
      .then(r => r.json())
      .then(d => setAuthed(!!d.authed))
      .catch(() => setAuthed(false))
  }, [])

  if (authed === null) return <div role="status" style={{ padding: 48 }}>Loading…</div>
  if (!authed) return <DemoView onLogin={() => setAuthed(true)} />
  if (new URLSearchParams(window.location.search).has('preview')) return <DemoView />
  return <OwnerDashboard onLogout={() => setAuthed(false)} />
}

function OwnerDashboard({ onLogout }) {
  const [tab, setTab] = useState('camera')
  const [stream, setStream] = useState(null)
  const [monitor, setMonitor] = useState(null)
  const [saving, setSaving] = useState(false)
  const [error, setError] = useState('')
  const [galleryTick, setGalleryTick] = useState(0)
  const settings = useRef(null)
  const [events, setEvents] = useState([])
  const [stale, setStale] = useState(false)
  const [predictionError, setPredictionError] = useState(false)

  useEffect(() => {
    let active = true
    const poll = async () => {
      try {
        const res = await fetch('/api/predictions')
        if (!res.ok) throw new Error()
        const data = await res.json()
        if (!active) return
        setEvents(data.events.reverse())
        setStale(data.stale)
        setPredictionError(false)
      } catch {
        if (active) setPredictionError(true)
      }
    }
    poll()
    const id = setInterval(poll, 3000)
    return () => { active = false; clearInterval(id) }
  }, [])

  useEffect(() => {
    let active = true
    const poll = async () => {
      try {
        const res = await fetch('/api/stream/status')
        if (!res.ok) throw new Error()
        const state = await res.json()
        if (active) setStream(state)
      } catch {
        if (active) setStream({ unavailable: true })
      }
    }
    poll()
    const id = setInterval(poll, 5000)
    return () => { active = false; clearInterval(id) }
  }, [])

  // Ignore polls started before a settings change, even on a slow connection.
  useEffect(() => {
    if (saving) return
    let active = true
    const poll = async () => {
      try {
        const res = await fetch('/api/monitor')
        if (!res.ok) throw new Error()
        const state = await res.json()
        if (!active) return
        if (typeof state.clipping !== 'boolean') {
          onLogout()
          return
        }
        setMonitor(state)
      } catch {
        if (active) setMonitor(undefined)
      }
    }
    poll()
    const id = setInterval(poll, 5000)
    return () => { active = false; clearInterval(id) }
  }, [saving, onLogout])

  const toggle = async key => {
    setSaving(true)
    setError('')
    try {
      const res = await fetch('/api/monitor', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ [key]: !monitor[key] }),
      })
      if (!res.ok) throw new Error()
      setMonitor(await res.json())
    } catch {
      setError('Could not confirm the change. Check the setting and try again.')
    } finally {
      setSaving(false)
    }
  }

  const logout = async () => {
    try {
      const res = await fetch('/api/auth/logout', { method: 'POST' })
      if (!res.ok) throw new Error()
      onLogout()
    } catch {
      setError('Could not log out. Check your connection and try again.')
    }
  }

  const paused = monitor?.enabled === false ? 'Monitoring off'
    : monitor?.clipping ? 'Clipping mode' : null
  const refreshGallery = () => setGalleryTick(n => n + 1)

  return (
    <div className="app">
      <header className="app-header">
        <div className="header-logo">
          <svg width="30" height="34" viewBox="0 0 32 36" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
            <path d="M10 17C2 2 10-5 14 16h4C21-4 30 1 22 17a9 9 0 0 1 5 8c0 6-5 9-11 9S5 31 5 25a9 9 0 0 1 5-8Z"/>
            <path d="M11 24h.1m9.8 0h.1M15 28h2" strokeLinecap="round" strokeWidth="2.6"/>
          </svg>
          burrowd
        </div>
        <nav className="header-tabs" aria-label="Owner tools">
          {Object.entries(tabs).map(([id, label]) => (
            <button key={id} aria-current={tab === id ? 'page' : undefined} onClick={() => setTab(id)}>
              {label}
            </button>
          ))}
        </nav>
        <button className="settings-btn" onClick={() => settings.current.showModal()} aria-haspopup="dialog">
          <svg width="18" height="18" viewBox="0 0 24 24" stroke="currentColor" fill="none" strokeWidth="1.8" strokeLinecap="round" aria-hidden="true">
            <path d="M3 7h4m6 0h8M3 17h9m6 0h3"/><circle cx="10" cy="7" r="3"/><circle cx="15" cy="17" r="3"/>
          </svg>
          Settings
        </button>
        <button className="logout-btn" onClick={logout}>Log out</button>
      </header>

      <dialog ref={settings} className="camera-dialog owner-settings" aria-labelledby="settings-heading">
        <div className="settings-head">
          <h2 id="settings-heading">Camera settings</h2>
          <button className="camera-btn" onClick={() => settings.current.close()}>Close</button>
        </div>
        {monitor ? [
          ['enabled', 'Monitoring', 'Turn off to release the camera.'],
          ['emailAlerts', 'Email alerts', paused ? 'Alerts are paused until normal monitoring resumes.' : 'Send email when an alert is triggered.'],
          ['clipping', 'Clipping mode', 'Collect training clips on motion. This pauses behavior predictions and alerts.'],
        ].map(([key, title, hint]) => (
          <button key={key} role="switch" aria-label={title} aria-checked={monitor[key]} disabled={saving}
            className="setting-row" onClick={() => toggle(key)}>
            <span>{title}<small>{hint}</small></span>
            <span className="setting-switch" />
          </button>
        )) : <p role="status">{monitor === null ? 'Checking settings…' : 'Settings unavailable. Retrying…'}</p>}
        {error && <p role="alert">{error}</p>}
      </dialog>
      {error && <p className="owner-notice" role="alert">{error}</p>}
      {monitor === undefined && <p className="owner-notice" role="status">Monitoring status unavailable. Retrying…</p>}
      {paused && <button className="owner-notice" onClick={() => settings.current.showModal()}>
        {paused}. {monitor.enabled ? 'Predictions and alerts are paused.' : 'The camera is disabled.'} Open settings
      </button>}

      {tab === 'label' && <LabelingStudio />}
      {tab === 'highlights' && <HighlightsManager />}
      {tab === 'train' && <TrainingStudio />}
      <main className="app-main" hidden={tab !== 'camera'}>
        <section className="col-main" aria-label="Camera">
          <AgentFeed live={monitor?.enabled === false ? false : stream?.live} health={stream?.health} detector={stream?.detector}
            unavailable={stream?.unavailable} latest={monitor && !paused && !predictionError && !stale && stream?.live && events[0]} onClipSaved={refreshGallery} />
          <ClippingPanel clippingOn={monitor?.clipping} onToggle={() => toggle('clipping')}
            disabled={!monitor || saving} onClipSaved={refreshGallery} />
        </section>
        <aside className="col-side">
          <ActivityLog events={events} failed={predictionError} paused={paused} stale={stale} />
          <RecordingGallery refreshTrigger={galleryTick} />
        </aside>
      </main>
      <style>{`
        .app {
          --text-muted: #ac9e8d;
          --text-secondary: #c7b9a6;
          --ui: system-ui, sans-serif;
          min-height: 100vh;
          padding-bottom: 32px;
          color-scheme: dark;
        }
        .app-header {
          display: flex;
          align-items: center;
          gap: 22px;
          padding: 0 max(4%, (100% - 1480px) / 2);
          background: var(--bg-surface);
          border-bottom: 1px solid var(--border);
        }
        .header-logo, .app-header button, .settings-head, .setting-row {
          display: flex;
          align-items: center;
          gap: 8px;
        }
        .header-logo { font: 600 26px var(--font-display); letter-spacing: -.04em; }
        .header-logo svg { color: var(--accent); }
        .header-tabs { display: flex; align-self: stretch; margin-right: auto; gap: 6px; }
        .app-header button, .setting-row {
          background: none;
          color: var(--text-secondary);
          font: 500 14px var(--ui);
          min-height: 44px;
        }
        .header-tabs button { min-height: 68px; padding: 0 14px; border-bottom: 3px solid transparent; }
        .app-header button:hover { color: var(--text-primary); }
        .header-tabs [aria-current] { color: var(--accent); border-color: var(--accent); }
        .app-header .settings-btn { color: var(--text-primary); }
        .app .owner-settings { width: min(440px, 94vw); padding: 12px 20px; }
        .settings-head, .setting-row { justify-content: space-between; padding: 8px 0 16px; }
        .setting-row { width: 100%; border-top: 1px solid var(--border); text-align: left; padding: 18px 0; gap: 22px; color: var(--text-primary); font-size: 16px; }
        .setting-row small { display: block; font-size: 13px; line-height: 1.5; margin-top: 4px; color: var(--text-secondary); }
        .setting-switch { flex: 0 0 42px; border-radius: 22px; padding: 3px; background: #675f56; }
        .setting-switch::before { content: ''; display: block; width: 18px; height: 18px; background: white; border-radius: 50%; }
        [aria-checked=true] .setting-switch { background: var(--green-dim); }
        [aria-checked=true] .setting-switch::before { margin-left: auto; }
        .owner-notice, .owner-settings [role=alert] { width: 100%; color: #f3cb85; font: 14px/1.5 var(--ui); background: #392a18; text-align: center; padding: 10px; }
        .app-main:not([hidden]) {
          display: grid;
          grid-template-columns: minmax(0, 1fr) clamp(340px, 28vw, 410px);
          align-items: start;
          gap: 24px;
          width: min(92%, 1480px);
          margin: 26px auto;
        }
        .col-main, .col-side { display: flex; flex-direction: column; gap: 16px; min-width: 0; }
        @media (max-width: 1000px) {
          .app-main:not([hidden]) { grid-template-columns: minmax(0, 1fr); gap: 16px; margin-top: 16px; }
          .col-side { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); align-items: start; }
          .app-header { gap: 14px; }
          .header-tabs button { padding: 0 8px; }
        }
        @media (max-width: 760px) {
          .app-header { flex-wrap: wrap; gap: 0 16px; padding-top: 6px; }
          .header-logo { margin-right: auto; font-size: 22px; gap: 4px; }
          .header-logo svg { width: 24px; }
          .header-tabs { order: 1; width: 100%; justify-content: space-between; gap: 0; }
          .app-header button { font-size: clamp(12px, 3.4vw, 14px); min-height: 44px; padding: 0; }
          .app-main:not([hidden]) { margin-top: 12px; }
          .col-side { display: flex; align-items: stretch; }
        }
      `}</style>
    </div>
  )
}
