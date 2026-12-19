import React, { useState, useRef, useId } from 'react'

const MIN_SIZE = 0.01
const STEP = 0.01
const ARROWS = { ArrowLeft: [-STEP, 0], ArrowRight: [STEP, 0], ArrowUp: [0, -STEP], ArrowDown: [0, STEP] }

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))
const round = (v) => Math.round(v * 10000) / 10000

// Same rule as load_zones() in server/scripts/zone_visits.py
const isValidRect = (r) =>
  Array.isArray(r) && r.length === 4 && r.every(v => typeof v === 'number') &&
  0 <= r[0] && r[0] < r[2] && r[2] <= 1 && 0 <= r[1] && r[1] < r[3] && r[3] <= 1

const zoneEntries = (data) => {
  if (!data || typeof data !== 'object' || Array.isArray(data)) {
    throw new Error('expected an object of named rectangles')
  }
  const entries = Object.entries(data)
  const bad = entries.find(([, rect]) => !isValidRect(rect))
  if (bad) throw new Error(`invalid rectangle for "${bad[0]}"`)
  return entries
}

const boxStyle = ([left, top, right, bottom]) => ({
  left: `${left * 100}%`,
  top: `${top * 100}%`,
  width: `${(right - left) * 100}%`,
  height: `${(bottom - top) * 100}%`,
})

export default function ZoneEditor({ imageRef }) {
  const [zones, setZones]       = useState([]) // [{ id, name, rect }]
  const [draft, setDraft]       = useState(null)
  const [redrawId, setRedrawId] = useState(null)
  const [message, setMessage]   = useState('')
  const [noFrame, setNoFrame]   = useState(false)
  const [ratio, setRatio]       = useState(16 / 9)
  const [sync, setSync]         = useState('idle') // idle, loading, failed, ready, saving
  const [saved, setSaved]       = useState('{}') // JSON last known to be on the server
  const dialogRef = useRef(null)
  const canvasRef = useRef(null)
  const stageRef  = useRef(null)
  const fileRef   = useRef(null)
  const addRef    = useRef(null)
  const dragRef   = useRef(null) // { pointerId, x, y }
  const nextId    = useRef(1)
  const titleId   = useId()

  const names = zones.map(z => z.name.trim())
  const problem = names.includes('') ? 'Every zone needs a name.'
    : new Set(names).size !== names.length ? 'Zone names must be unique.'
    : ''
  const zoneData = Object.fromEntries(zones.map(z => [z.name.trim(), z.rect]))
  const syncText = {
    loading: 'Loading saved zones.',
    failed: 'Could not load saved zones. Retry before saving.',
    ready: JSON.stringify(zoneData) === saved ? 'No unsaved changes.' : 'Unsaved changes.',
    saving: 'Saving zones.',
  }[sync]

  const snapshot = () => {
    const img = imageRef.current
    const canvas = canvasRef.current
    if (!img?.naturalWidth || !canvas) return false
    try {
      // Keep coordinates relative to the full source frame.
      canvas.width = img.naturalWidth
      canvas.height = img.naturalHeight
      canvas.getContext('2d').drawImage(img, 0, 0)
    } catch (err) {
      if (err.name !== 'InvalidStateError') throw err
      return false
    }
    setRatio(img.naturalWidth / img.naturalHeight)
    return true
  }

  const open = () => {
    const ok = snapshot()
    setNoFrame(!ok)
    if (!ok) return
    dialogRef.current.showModal()
    if (sync === 'idle') loadZones()
  }

  const loadZones = async () => {
    setSync('loading')
    try {
      const res = await fetch('/api/stream/zones')
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      const data = await res.json()
      const loaded = zoneEntries(data).map(([name, rect]) => ({ id: nextId.current++, name, rect }))
      // Keep anything drawn or imported before the load finished.
      setZones(zs => [...loaded, ...zs])
      setSaved(JSON.stringify(data))
      setSync('ready')
    } catch {
      setSync('failed')
    }
  }

  const saveZones = async () => {
    const body = JSON.stringify(zoneData)
    setSync('saving')
    setMessage('')
    try {
      const res = await fetch('/api/stream/zones', {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body,
      })
      if (!res.ok) throw new Error(`HTTP ${res.status}`)
      // Leave zones alone so edits made during the save survive.
      setSaved(body)
    } catch (err) {
      setMessage(`Could not save zones. ${err.message}`)
    }
    setSync('ready')
  }

  const resetDrawing = () => {
    dragRef.current = null
    setDraft(null)
    setRedrawId(null)
  }

  const addZone = (rect) => {
    const id = nextId.current++
    setZones(zs => {
      let n = 1
      while (zs.some(z => z.name.trim() === `zone ${n}`)) n++
      return [...zs, { id, name: `zone ${n}`, rect }]
    })
  }

  const updateZone = (id, patch) =>
    setZones(zs => zs.map(z => (z.id === id ? { ...z, ...patch } : z)))

  const deleteZone = (id) => {
    setZones(zs => zs.filter(z => z.id !== id))
    if (redrawId === id) setRedrawId(null)
    addRef.current?.focus() // the focused Delete button is about to unmount
  }

  // ── Pointer drawing ─────────────────────────────────────
  const pointAt = (e) => {
    const r = stageRef.current.getBoundingClientRect()
    return {
      x: round(clamp((e.clientX - r.left) / r.width, 0, 1)),
      y: round(clamp((e.clientY - r.top) / r.height, 0, 1)),
    }
  }

  const dragRect = (e) => {
    const { x, y } = dragRef.current
    const p = pointAt(e)
    return [Math.min(x, p.x), Math.min(y, p.y), Math.max(x, p.x), Math.max(y, p.y)]
  }

  const onPointerDown = (e) => {
    if (dragRef.current || !e.isPrimary || e.button !== 0) return
    e.currentTarget.setPointerCapture(e.pointerId)
    dragRef.current = { pointerId: e.pointerId, ...pointAt(e) }
    setMessage('')
  }

  const onPointerMove = (e) => {
    if (dragRef.current?.pointerId === e.pointerId) setDraft(dragRect(e))
  }

  const onPointerUp = (e) => {
    if (dragRef.current?.pointerId !== e.pointerId) return
    const rect = dragRect(e)
    dragRef.current = null
    setDraft(null)
    if (rect[2] - rect[0] < MIN_SIZE || rect[3] - rect[1] < MIN_SIZE) {
      setMessage('Drag a larger rectangle.')
      return
    }
    if (redrawId !== null) {
      updateZone(redrawId, { rect })
      setRedrawId(null)
    } else {
      addZone(rect)
    }
  }

  const onPointerCancel = (e) => {
    if (dragRef.current?.pointerId !== e.pointerId) return
    dragRef.current = null
    setDraft(null)
  }

  // Keyboard equivalent: arrows move a focused zone, Shift+arrows resize it.
  const onZoneKey = (e, { id, rect: [left, top, right, bottom] }) => {
    const delta = ARROWS[e.key]
    if (!delta) return
    e.preventDefault()
    let [dx, dy] = delta
    let rect
    if (e.shiftKey) {
      rect = [left, top, clamp(right + dx, left + MIN_SIZE, 1), clamp(bottom + dy, top + MIN_SIZE, 1)]
    } else {
      dx = clamp(dx, -left, 1 - right)
      dy = clamp(dy, -top, 1 - bottom)
      rect = [left + dx, top + dy, right + dx, bottom + dy]
    }
    rect = rect.map(round)
    if (isValidRect(rect)) updateZone(id, { rect })
  }

  const startRedraw = (id) => {
    setRedrawId(redrawId === id ? null : id)
    setMessage('')
    stageRef.current.scrollIntoView({ block: 'nearest' })
  }

  // ── zones.json ──────────────────────────────────────────
  const exportZones = () => {
    const url = URL.createObjectURL(
      new Blob([JSON.stringify(zoneData, null, 2) + '\n'], { type: 'application/json' })
    )
    const a = document.createElement('a')
    a.href = url
    a.download = 'zones.json'
    a.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  const importZones = async (e) => {
    const file = e.target.files[0]
    e.target.value = '' // let the same file be picked again
    if (!file) return
    if (file.size > 1024 * 1024) return setMessage('Zone file exceeds 1 MB.')
    try {
      const entries = zoneEntries(JSON.parse(await file.text()))
      if (!entries.length) throw new Error('expected an object of named rectangles')
      if (zones.length && !window.confirm('Replace the current zones with the imported file?')) return
      resetDrawing()
      setZones(entries.map(([name, rect]) => ({ id: nextId.current++, name, rect })))
      setMessage(`Imported ${entries.length} zone${entries.length === 1 ? '' : 's'}.`)
    } catch (err) {
      setMessage(err instanceof SyntaxError ? 'Invalid JSON.' : `Could not import zones. ${err.message}`)
    }
  }

  const redrawing = zones.find(z => z.id === redrawId)

  return (
    <>
      <button type="button" className="camera-btn" onClick={open}>Edit zones</button>
      <span className="zone-unavailable" role="status">{noFrame ? 'No camera frame available yet.' : ''}</span>

      <dialog
        ref={dialogRef}
        className="camera-dialog zone-dialog"
        aria-labelledby={titleId}
        onClose={() => { resetDrawing(); setMessage('') }}
      >
        <div className="zone-head">
          <h2 id={titleId}>Zones</h2>
          <button type="button" className="camera-btn" onClick={() => dialogRef.current.close()}>Close</button>
        </div>

        <p className="zone-hint">
          {redrawing
            ? `Drag a new rectangle for "${redrawing.name}".`
            : 'Drag to draw a zone. Visits count when the bottom center of the rabbit box is inside, so include the floor. Use Add zone and focus the rectangle to move it with arrows or resize with Shift and arrows.'}
        </p>

        <div
          ref={stageRef}
          className="zone-stage"
          style={{ '--zone-ratio': ratio }}
          onPointerDown={onPointerDown}
          onPointerMove={onPointerMove}
          onPointerUp={onPointerUp}
          onPointerCancel={onPointerCancel}
        >
          <canvas ref={canvasRef} role="img" aria-label="Still frame from the camera" />
          {zones.map(z => (
            <div
              key={z.id}
              className={`zone-box${z.id === redrawId ? ' zone-box-redraw' : ''}`}
              style={boxStyle(z.rect)}
              tabIndex={0}
              role="application"
              aria-label={`${z.name || 'Unnamed zone'}: left ${Math.round(z.rect[0] * 100)}%, top ${Math.round(z.rect[1] * 100)}%, right ${Math.round(z.rect[2] * 100)}%, bottom ${Math.round(z.rect[3] * 100)}%. Arrows move, Shift+arrows resize.`}
              onKeyDown={(e) => onZoneKey(e, z)}
            >
              <span>{z.name}</span>
            </div>
          ))}
          {draft && <div className="zone-box zone-box-draft" style={boxStyle(draft)} />}
        </div>

        {zones.length > 0 && (
          <ul className="zone-list">
            {zones.map(z => (
              <li key={z.id}>
                <input
                  type="text"
                  value={z.name}
                  aria-label="Zone name"
                  onChange={(e) => updateZone(z.id, { name: e.target.value })}
                />
                <button
                  type="button"
                  className="camera-btn"
                  aria-pressed={z.id === redrawId}
                  aria-label={`Redraw ${z.name}`}
                  onClick={() => startRedraw(z.id)}
                >
                  Redraw
                </button>
                <button
                  type="button"
                  className="camera-btn zone-btn-delete"
                  aria-label={`Delete ${z.name}`}
                  onClick={() => deleteZone(z.id)}
                >
                  Delete
                </button>
              </li>
            ))}
          </ul>
        )}

        <p className="zone-message" role="status">{problem || message}</p>
        <p className="zone-hint" role="status">{syncText}</p>

        <div className="zone-actions">
          <button ref={addRef} type="button" className="camera-btn" onClick={() => addZone([0.4, 0.4, 0.6, 0.6])}>
            Add zone
          </button>
          <button
            type="button"
            className="camera-btn"
            onClick={() => setMessage(snapshot() ? '' : 'No camera frame available.')}
          >
            New snapshot
          </button>
          <button
            type="button"
            className="camera-btn"
            onClick={() => fileRef.current.click()}
            disabled={sync === 'loading'}
          >
            Import
          </button>
          <input ref={fileRef} type="file" accept=".json,application/json" hidden onChange={importZones} />
          <button
            type="button"
            className="camera-btn"
            onClick={exportZones}
            disabled={!zones.length || !!problem}
          >
            Export zones.json
          </button>
          {sync === 'failed' && (
            <button
              type="button"
              className="camera-btn"
              onClick={() => {
                addRef.current?.focus() // this button is about to unmount
                loadZones()
              }}
            >
              Retry loading
            </button>
          )}
          <button
            type="button"
            className="camera-btn zone-btn-primary"
            onClick={saveZones}
            disabled={sync !== 'ready' || !!problem}
          >
            Save zones
          </button>
        </div>
      </dialog>

      <style>{`
        .camera-btn[aria-pressed="true"] { color: var(--accent); border-color: var(--accent); background: var(--accent-glow); }
        .zone-btn-primary { color: var(--accent); border-color: var(--accent-soft); }
        .zone-btn-delete:hover:not(:disabled) { border-color: var(--red); }

        .zone-unavailable { font-size: 11px; color: var(--text-secondary); align-self: center; }
        .zone-unavailable:empty { display: none; }

        .zone-dialog[open] { display: flex; flex-direction: column; gap: 10px; }
        .zone-dialog > * { flex-shrink: 0; }

        .zone-head { display: flex; align-items: center; justify-content: space-between; }
        .zone-hint, .zone-message { font-size: 11px; color: var(--text-secondary); overflow-wrap: anywhere; }
        .zone-message { color: var(--accent); }
        .zone-message:empty { display: none; }

        /* No border or padding here: pointer math uses this box as the frame. */
        .zone-stage {
          position: relative;
          align-self: center;
          width: min(100%, calc(60vh * var(--zone-ratio)));
          aspect-ratio: var(--zone-ratio);
          overflow: hidden;
          background: var(--bg-deep);
          cursor: crosshair;
          touch-action: none;
          user-select: none;
          -webkit-user-select: none;
        }
        .zone-stage canvas { display: block; width: 100%; height: 100%; }

        .zone-box {
          position: absolute;
          border: 2px solid var(--accent);
          background: var(--accent-glow);
          pointer-events: none;
        }
        .zone-box span {
          position: absolute;
          top: 0;
          left: 0;
          padding: 0 5px;
          font-size: 10px;
          white-space: nowrap;
          background: rgba(15, 13, 10, 0.8);
        }
        .zone-dialog .zone-box:focus-visible { outline: 2px solid var(--text-primary); outline-offset: -4px; }
        .zone-box-redraw { border-style: dashed; opacity: 0.6; }
        .zone-box-draft { border-style: dashed; border-color: var(--text-primary); }

        .zone-list { list-style: none; display: flex; flex-direction: column; gap: 6px; }
        .zone-list li { display: flex; gap: 6px; }
        .zone-list input {
          flex: 1;
          min-width: 0;
          background: var(--bg-card);
          border: 1px solid var(--border);
          border-radius: var(--radius);
          color: var(--text-primary);
          font-family: var(--font-mono);
          font-size: 12px;
          padding: 5px 10px;
        }

        .zone-actions { display: flex; flex-wrap: wrap; gap: 6px; }
        .zone-btn-primary { margin-left: auto; }

        @media (max-width: 640px), (pointer: coarse) {
          .zone-list input { min-height: 44px; }
          .zone-list input { font-size: 16px; } /* smaller text makes iOS zoom on focus */
          .zone-btn-primary { margin-left: 0; }
        }
      `}</style>
    </>
  )
}
