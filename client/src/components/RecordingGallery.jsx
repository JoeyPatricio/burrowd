import React, { useState, useEffect, useCallback, useRef } from 'react'
import { ALL_CODES, LABEL_META, LABEL_COLOR as BASE_COLOR } from '../labels'

const localDay = iso => new Date(iso).toLocaleDateString()

const dateTime = new Intl.DateTimeFormat(undefined, {
  month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', second: '2-digit',
})

function source(filename) {
  if (filename.startsWith('recording-periodic-')) return 'Scheduled'
  if (filename.startsWith('recording-manual-')) return 'Saved manually'
  if (filename.startsWith('recording-clip-')) return 'Clipping mode'
  if (filename.startsWith('recording-import-')) return 'Imported'
  return 'Automatic'
}

// Generated from the ethogram (labels.js) rather than hand-listed, so the
// gallery filters cannot drift out of sync with what the studio can assign.
const FILTER_OPTIONS = [
  { value: 'all', label: 'All behaviors' },
  ...ALL_CODES.map((id) => ({ value: id, label: LABEL_META[id].short })),
  { value: 'unlabeled', label: 'Unlabeled' },
]

export default React.memo(function RecordingGallery({ refreshTrigger }) {
  const [recordings, setRecordings] = useState([])
  const [labels, setLabels]         = useState({})
  const [loading, setLoading]       = useState(false)
  const [loadError, setLoadError] = useState(false)
  const [filter, setFilter]         = useState('all')

  // `quiet` skips the loading state. Only the first load should blank the list
  // behind a "Loading…" placeholder; a background refresh that did that would
  // make the gallery flicker empty every minute.
  const fetchAll = useCallback(async ({ quiet = false } = {}) => {
    if (!quiet) setLoading(true)
    try {
      const [recRes, lblRes] = await Promise.all([
        fetch('/api/recordings'),
        fetch('/api/labels'),
      ])
      if (!recRes.ok || !lblRes.ok) throw new Error()
      const { recordings: recs } = await recRes.json()
      const { labels: lbls }     = await lblRes.json()
      setRecordings((recs || []).sort((a, b) => new Date(b.createdAt) - new Date(a.createdAt)))
      setLabels(lbls || {})
      setLoadError(false)
    } catch {
      setLoadError(true)
    } finally {
      if (!quiet) setLoading(false)
    }
  }, [])

  // Refresh after manual saves and periodically for clips added by the agent.
  const loadedOnce = useRef(false)
  useEffect(() => {
    fetchAll({ quiet: loadedOnce.current })
    loadedOnce.current = true
  }, [fetchAll, refreshTrigger])

  useEffect(() => {
    const id = setInterval(() => fetchAll({ quiet: true }), 60000)
    return () => clearInterval(id)
  }, [fetchAll])

  const dialog = useRef(null)
  const [selected, setSelected] = useState(null)
  const [confirming, setConfirming] = useState(false)
  const [deleting, setDeleting] = useState(false)
  const [deleteError, setDeleteError] = useState(false)
  const [playError, setPlayError] = useState(false)
  const [day, setDay] = useState('')

  const dates = new Set(recordings.map(r => localDay(r.createdAt)))
  if (day) dates.add(day)
  const filtered = recordings.filter(r => {
    if (day && localDay(r.createdAt) !== day) return false
    return filter === 'all' || (labels[r.filename] ?? 'unlabeled') === filter
  })
  const index = filtered.findIndex(r => r.filename === selected?.filename)

  const play = recording => {
    setSelected(recording)
    setPlayError(false)
    setDeleteError(false)
    setConfirming(false)
    if (!dialog.current.open) dialog.current.showModal()
  }

  const deleteRecording = async () => {
    setDeleting(true)
    setDeleteError(false)
    try {
      const res = await fetch(`/api/recordings/${encodeURIComponent(selected.filename)}`, { method: 'DELETE' })
      if (!res.ok) throw new Error()
      setRecordings(prev => prev.filter(r => r.filename !== selected.filename))
      dialog.current.close()
    } catch {
      setDeleteError(true)
    } finally {
      setDeleting(false)
    }
  }

  return (
    <section className="recordings">
      <h2>Recordings <span>{filtered.length} / {recordings.length}</span></h2>
      <div className="recording-filters">
        <select aria-label="Filter by behavior" value={filter} onChange={e => setFilter(e.target.value)}>
          {FILTER_OPTIONS.map(opt => <option key={opt.value} value={opt.value}>{opt.label}</option>)}
        </select>
        <select aria-label="Filter by local date" value={day} onChange={e => setDay(e.target.value)}>
          <option value="">All dates</option>
          {[...dates].map(date => (
            <option key={date}>{date}</option>
          ))}
        </select>
      </div>
      {loadError && <p role="alert">Couldn’t refresh recordings. <button className="camera-btn" onClick={() => fetchAll()}>Retry</button></p>}
      {loading && <p role="status">Loading recordings…</p>}
      {!loading && !loadError && filtered.length === 0 && (
        <p>{day || filter !== 'all' ? 'No clips match these filters.' : 'No recordings yet. Use Save clip on the live camera.'}</p>
      )}
      <div className="recordings-list" key={day + filter}>
        {filtered.map(recording => {
          const label = labels[recording.filename]
          return (
            <button key={recording.filename} className="recording-row" onClick={() => play(recording)}>
              <svg width="36" height="36" viewBox="0 0 36 36" fill="currentColor" aria-hidden="true">
                <circle cx="18" cy="18" r="18" opacity=".12"/><path d="M15 11.5v13l10-6.5Z"/>
              </svg>
              <span>
                <time dateTime={recording.createdAt}>{dateTime.format(new Date(recording.createdAt))}</time>
                <small>{source(recording.filename)}</small>
              </span>
              <span className="recording-label" style={{ color: BASE_COLOR[label] }}>{LABEL_META[label]?.short ?? label ?? 'Unlabeled'}</span>
            </button>
          )
        })}
      </div>

      <dialog className="camera-dialog clip-player" ref={dialog} aria-label="Recording playback"
        onCancel={e => { if (deleting) e.preventDefault() }} onClose={() => setSelected(null)}>
        <div className="player-actions">
          <strong>{selected && dateTime.format(new Date(selected.createdAt))}</strong>
          <button className="camera-btn" disabled={deleting} onClick={() => dialog.current.close()}>Close</button>
        </div>
        {selected && (
          <>
            <video key={selected.filename} src={`/recordings/${encodeURIComponent(selected.filename)}`}
              controls playsInline muted autoPlay onError={() => setPlayError(true)} />
            {playError && <p role="alert">Couldn’t play this recording.</p>}
            {confirming ? (
              <>
                <p>Delete this recording permanently?</p>
                <div className="player-actions">
                  <button className="camera-btn" disabled={deleting} onClick={() => setConfirming(false)}>Cancel</button>
                  <button className="camera-btn remove" disabled={deleting} onClick={deleteRecording}>
                    {deleting ? 'Deleting…' : 'Delete permanently'}
                  </button>
                </div>
                {deleteError && <p role="alert">Couldn’t delete the recording. Try again.</p>}
              </>
            ) : (
              <div className="player-actions">
                <button className="camera-btn" disabled={index <= 0} onClick={() => play(filtered[index - 1])}>Newer</button>
                <button className="camera-btn" disabled={index < 0 || index + 1 >= filtered.length} onClick={() => play(filtered[index + 1])}>Older</button>
                <button className="camera-btn remove" onClick={() => { setDeleteError(false); setConfirming(true) }}>Delete</button>
              </div>
            )}
          </>
        )}
      </dialog>
      <style>{`
        .recordings h2, .recording-filters, .recording-row, .player-actions {
          display: flex;
          align-items: center;
          gap: 10px;
        }
        .recordings h2 span, .recording-label {
          margin-left: auto;
          color: var(--text-muted);
          font: 12px var(--ui);
        }
        .recording-filters { padding: 0 16px 14px; }
        .recording-filters select {
          flex: 1;
          min-width: 0;
          background: var(--bg-card);
          border: 1px solid var(--border-light);
          border-radius: var(--radius);
          color: var(--text-primary);
          font: 13px var(--ui);
          padding: 8px;
        }
        .recordings-list { max-height: 350px; overflow-y: auto; }
        .recording-row {
          width: 100%;
          padding: 12px 16px;
          text-align: left;
          background: none;
          border-top: 1px solid var(--border);
          color: var(--text-primary);
          font: 500 14px/1.5 var(--ui);
        }
        .recording-row svg { color: var(--accent); flex-shrink: 0; }
        .recording-row small { display: block; color: var(--text-muted); font-weight: 400; }
        .recording-row:hover { background: var(--bg-card-hover); }
        .app .recording-row:focus-visible { outline-offset: -3px; }
        .clip-player video { display: block; width: 100%; max-height: 60dvh; background: #000; border-radius: var(--radius); margin: 14px 0; }
        .player-actions > :last-child { margin-left: auto; }
        .player-actions .remove { color: #f5a89e; }
        .clip-player p { padding: 8px 0 14px; }
        @media (max-width: 760px), (pointer: coarse) {
          .recording-filters select { min-height: 44px; }
        }
      `}</style>
    </section>
  )
})
