import React, { useState, useEffect, useRef } from 'react'
import ZoneEditor from './ZoneEditor.jsx'
import Heatmap from './Heatmap.jsx'
import { LABEL_COLOR as BASE_COLOR, LABEL_PHRASE as PHRASE } from '../labels.js'

const warnings = {
  frozen: 'Frame unchanged for 10 seconds or more',
  low_detail: 'Low detail. Check for glare or a blocked lens.',
  view_changed: 'View changed. Check for obstructions or camera movement.',
  unreadable: 'Cannot read the camera frame',
  checking: 'Checking the camera view',
}

/**
 * AgentFeed
 * Live MJPEG view from the headless camera agent, with the agent's latest
 * prediction overlaid. Replaces the browser-webcam view when the agent runs.
 */
export default function AgentFeed({ live, health, detector, unavailable, latest, onClipSaved }) {
  const imageRef = useRef(null)
  const [referenceError, setReferenceError] = useState(false)
  const warning = live && warnings[health?.issue]
  const resetReference = async () => {
    try {
      const response = await fetch('/api/stream/reference', { method: 'POST' })
      setReferenceError(!response.ok)
    } catch {
      setReferenceError(true)
    }
  }
  const [boxes, setBoxes] = useState(false)
  const [previewFailed, setPreviewFailed] = useState(false)
  useEffect(() => {
    if (!previewFailed || !live) return
    const retry = setTimeout(() => setPreviewFailed(false), 5000)
    return () => clearTimeout(retry)
  }, [previewFailed, live])
  const [recording, setRecording] = useState(false)
  const [flash, setFlash]       = useState('')
  // Two fullscreen modes: native (desktop, Android) and a CSS overlay fallback
  // for iOS Safari, which only allows native fullscreen on <video> elements.
  // Our MJPEG feed is an <img>, so el.requestFullscreen is unavailable there.
  const [nativeFull, setNativeFull] = useState(false)
  const [cssFull, setCssFull]       = useState(false)
  const isFull = nativeFull || cssFull
  const containerRef = useRef(null)

  const toggleFullscreen = () => {
    const el = containerRef.current
    if (!el) return
    if (nativeFull) { document.exitFullscreen?.(); return }
    if (cssFull)    { setCssFull(false); return }
    if (el.requestFullscreen && document.fullscreenEnabled) {
      el.requestFullscreen().catch(() => setCssFull(true)) // fall back if it rejects
    } else {
      setCssFull(true) // iOS or unsupported, so use the CSS overlay
    }
  }

  // Keep native state in sync (e.g. exiting via Esc or the system gesture)
  useEffect(() => {
    const onChange = () => setNativeFull(document.fullscreenElement === containerRef.current)
    document.addEventListener('fullscreenchange', onChange)
    return () => document.removeEventListener('fullscreenchange', onChange)
  }, [])

  // Esc exits the CSS-overlay mode (native fullscreen handles its own Esc)
  useEffect(() => {
    if (!cssFull) return
    const onKey = (e) => { if (e.key === 'Escape') setCssFull(false) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [cssFull])

  const recordNow = async () => {
    setRecording(true)
    try {
      const res = await fetch('/api/recordings/grab', { method: 'POST' })
      const d   = await res.json()
      setFlash(res.ok ? '✓ Saved clip' : `✕ ${d.error || 'Failed'}`)
      if (res.ok) onClipSaved?.() // tell the gallery to refetch, or the clip won't appear until reload
    } catch {
      setFlash('✕ Failed')
    } finally {
      setRecording(false)
      setTimeout(() => setFlash(''), 2500)
    }
  }

  const predictedAt = latest && new Date(latest.time)
  const today = predictedAt && predictedAt.toDateString() === new Date().toDateString()
  const base = latest ? latest.label.replace('ml_', '') : null

  return (
    <>
    <div className={`agent-feed${cssFull ? ' css-full' : ''}`} ref={containerRef}>
      {!previewFailed && <img ref={imageRef} className="agent-stream" src={boxes && detector ? '/api/stream/live?boxes=true' : '/api/stream/live'}
        alt="Live bunny cam (agent)" onError={() => {
          if (boxes) {
            setBoxes(false)
            setFlash('Rabbit detection unavailable')
            setTimeout(() => setFlash(''), 2500)
          } else {
            setPreviewFailed(true)
          }
        }} />}

      {live && !previewFailed ? (
        <div className="agent-badge"><span className="agent-dot" /> Live</div>
      ) : (
        <div className="agent-offline" role="status">
          {unavailable ? 'Camera status unavailable' : live === false ? 'Camera offline'
            : previewFailed ? 'Preview unavailable. Retrying…' : 'Connecting…'}
          {live === false && <small>Waiting for new frames</small>}
        </div>
      )}

      <button className="agent-record-btn" onClick={recordNow} disabled={recording || !live} title="Save the most recent finished segment">
        <span className="agent-record-dot" />
        {recording ? 'Saving…' : 'Save clip'}
      </button>

      {flash && <div className="agent-flash" role="status">{flash}</div>}

      {latest && !previewFailed && (
        <div className="agent-pred" style={{ borderColor: BASE_COLOR[base] }}>
          <span className="agent-pred-label" style={{ color: BASE_COLOR[base] }}>
            {PHRASE[base] ?? base}
          </span>
          <span className="agent-pred-conf">
            {latest.confidence != null && `${latest.confidence}% `}
            at {predictedAt.toLocaleString([], {
              ...(!today && { month: 'short', day: 'numeric' }), hour: 'numeric', minute: '2-digit',
            })}
          </span>
        </div>
      )}

      <button
        className="agent-fs-btn"
        onClick={toggleFullscreen}
        title={isFull ? 'Exit fullscreen' : 'View fullscreen'}
        aria-label={isFull ? 'Exit fullscreen' : 'View fullscreen'}
      >
        {isFull ? (
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M9 3v6H3M21 9h-6V3M15 21v-6h6M3 15h6v6"/></svg>
        ) : (
          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round"><path d="M3 9V3h6M21 9V3h-6M3 15v6h6M21 15v6h-6"/></svg>
        )}
        <span className="agent-fs-text">{isFull ? 'Exit' : 'Fullscreen'}</span>
      </button>

      <style>{`
        .camera-btn {
          background: none;
          border: 1px solid var(--border);
          border-radius: var(--radius);
          color: var(--text-secondary);
          font: 500 13px var(--ui);
          min-height: 36px;
          padding: 6px 12px;
          transition: all 0.15s;
        }
        .camera-btn:hover:not(:disabled) { color: var(--text-primary); border-color: var(--accent); }
        .camera-btn:disabled { opacity: 0.5; cursor: default; }
        .camera-dialog {
          margin: auto;
          width: min(760px, calc(100vw - 24px));
          max-width: none;
          max-height: calc(100vh - 24px);
          max-height: calc(100dvh - 24px);
          overflow-y: auto;
          padding: 14px;
          background: var(--bg-surface);
          color: var(--text-primary);
          border: 1px solid var(--border);
          border-radius: var(--radius-lg);
        }
        .camera-dialog::backdrop { background: rgba(15, 13, 10, 0.8); }
        .camera-dialog h2 { font-family: var(--font-display); font-size: 18px; font-weight: 600; }
        @media (max-width: 640px), (pointer: coarse) {
          .camera-btn { min-height: 44px; }
        }
        .camera-tools {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          gap: 8px;
          font-size: 12px;
          color: var(--text-secondary);
        }
        .camera-tools .camera-warning { color: var(--accent); }
        .camera-tools .detail { margin-right: auto; }
        .agent-feed {
          position: relative;
          width: 100%;
          aspect-ratio: 16 / 9;
          background: var(--bg-deep);
          border-radius: var(--radius-lg);
          overflow: hidden;
          border: 1px solid var(--border);
        }

        .agent-stream {
          width: 100%;
          height: 100%;
          object-fit: cover;
          display: block;
        }

        .agent-badge, .agent-record-btn, .agent-fs-btn {
          position: absolute;
          display: flex;
          align-items: center;
          gap: 8px;
          padding: 9px 12px;
          background: rgba(15, 13, 10, 0.78);
          backdrop-filter: blur(6px);
          border: 1px solid #ffffff30;
          border-radius: 9px;
          color: white;
          font: 500 13px var(--ui);
        }
        .agent-badge { top: 12px; left: 12px; padding: 7px 12px; }
        .agent-record-btn { top: 12px; right: 12px; }
        .agent-fs-btn { bottom: 12px; right: 12px; }
        .agent-offline {
          position: absolute;
          inset: 0;
          display: grid;
          place-content: center;
          text-align: center;
          background: var(--bg-surface);
          font: 600 22px var(--font-display);
        }
        .agent-offline small { margin-top: 4px; color: var(--text-secondary); font: 14px var(--ui); }
        .agent-dot {
          width: 6px; height: 6px; border-radius: 50%;
          background: #7dff7d;
          box-shadow: 0 0 0 3px #7dff7d22;
        }
        .agent-record-btn:hover:not(:disabled) { border-color: var(--red); color: #fff; }
        .agent-record-btn:disabled { opacity: 0.6; cursor: default; }
        .agent-record-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--red, #ff4444); }

        .agent-flash {
          position: absolute;
          top: 58px;
          right: 12px;
          background: rgba(15, 13, 10, 0.85);
          border: 1px solid var(--border);
          border-radius: 5px;
          padding: 4px 10px;
          font: 14px var(--ui);
          color: white;
        }

        .agent-pred {
          position: absolute;
          bottom: 12px;
          left: 12px;
          background: rgba(15, 13, 10, 0.82);
          backdrop-filter: blur(8px);
          border: 1px solid;
          border-radius: 6px;
          padding: 6px 12px;
          display: flex;
          align-items: baseline;
          gap: 8px;
        }
        .agent-pred-label { font: 500 14px var(--ui); }
        .agent-pred-conf { color: #e1dacf; font: 12px var(--ui); }

        .agent-fs-btn:hover { border-color: var(--accent); color: #fff; }
        .agent-fs-btn svg { display: block; }

        /* Fullscreen: fill the screen and show the whole frame (no crop) */
        .agent-feed:fullscreen {
          width: 100vw;
          height: 100vh;
          aspect-ratio: auto;
          border-radius: 0;
          border: none;
          background: #000;
        }
        .agent-feed:fullscreen .agent-stream { object-fit: contain; }

        /* CSS-overlay fullscreen fallback (iOS Safari). Uses dvh so it accounts
           for the mobile browser's dynamic toolbar. */
        .agent-feed.css-full {
          position: fixed;
          inset: 0;
          width: 100vw;
          height: 100vh;
          height: 100dvh;
          aspect-ratio: auto;
          z-index: 9999;
          border-radius: 0;
          border: none;
          background: #000;
        }
        .agent-feed.css-full .agent-stream { object-fit: contain; }

        /* On phones the labels would crowd the frame, so show icons only */
        @media (max-width: 540px) {
          .agent-fs-text { display: none; }
          .camera-tools .detail { width: 100%; font-size: 11px; }
          .camera-tools .detail:empty { display: none; }
          .camera-tools > .camera-btn { flex: 1; font-size: 12px; padding: 4px; }
          .camera-tools .camera-warning { width: 100%; }
          .agent-pred { flex-direction: column; }
          .agent-fs-btn,
          .agent-record-btn { padding: 7px 10px; }
        }
        .agent-feed:is(.css-full, :fullscreen) .agent-badge {
          top: max(12px, env(safe-area-inset-top));
          left: max(12px, env(safe-area-inset-left));
        }
        .agent-feed:is(.css-full, :fullscreen) .agent-record-btn {
          top: max(12px, env(safe-area-inset-top));
          right: max(12px, env(safe-area-inset-right));
        }
        .agent-feed:is(.css-full, :fullscreen) .agent-fs-btn {
          bottom: max(12px, env(safe-area-inset-bottom));
          right: max(12px, env(safe-area-inset-right));
        }
        @media (max-width: 640px), (pointer: coarse) {
          .agent-record-btn, .agent-fs-btn { min-height: 44px; min-width: 44px; }
          .agent-pred { max-width: calc(100% - 80px); flex-wrap: wrap; gap: 2px 8px; }
          .agent-pred-label { font-size: 12px; overflow-wrap: anywhere; }
          .agent-flash { top: 60px; max-width: calc(100% - 24px); }
        }
      `}</style>
    </div>
    <div className="camera-tools">
      {warning && <span className="camera-warning" role="status">{warning}</span>}
      <span className="detail" title="Average edge strength. Compare the same view under similar lighting.">
        {live && health?.detail != null && `Image detail ${health.detail.toFixed(1)}`}
      </span>
      {live && health?.issue === 'view_changed' && (
        <button type="button" className="camera-btn" onClick={resetReference}>
          {referenceError ? 'Reset failed. Retry' : 'Use current view'}
        </button>
      )}
      {detector && (
        <button className="camera-btn" disabled={!live || previewFailed} aria-pressed={boxes} onClick={() => setBoxes(!boxes)}>
          {boxes ? 'Hide boxes' : 'Show boxes'}
        </button>
      )}
      <ZoneEditor imageRef={imageRef} />
      <Heatmap imageRef={imageRef} />
    </div>
    </>
  )
}
