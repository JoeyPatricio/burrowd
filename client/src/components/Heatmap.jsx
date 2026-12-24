import React, { useEffect, useRef, useState } from 'react'

const MAX_BYTES = 50 * 1024 * 1024
const CANVAS_W = 960
const GRID_W = 160
const SIGMA = 3.5 // blur radius in grid cells, about 2% of the frame width
const STOPS = [[92, 50, 168], [214, 54, 108], [250, 146, 40], [255, 244, 170]]
const LEGEND = `linear-gradient(90deg, ${STOPS.map(c => `rgb(${c.join(',')})`).join(', ')})`

const validBox = box =>
  Array.isArray(box) && box.length === 4 &&
  box.every(v => typeof v === 'number' && v >= 0 && v <= 1) &&
  box[0] < box[2] && box[1] < box[3]

const validSample = sample =>
  Array.isArray(sample) && sample.length === 2 && Number.isInteger(sample[0]) &&
  Array.isArray(sample[1]) && sample[1].every(validBox)

const validRow = row =>
  typeof row?.clip === 'string' && Array.isArray(row.samples) && row.samples.every(validSample)

const validCount = value => Number.isInteger(value) && value >= 0

const reviews = { unreviewed: 'Unreviewed', correct: 'Correct', false_positive: 'False positive', uncertain: 'Uncertain' }

const clipReviews = { unreviewed: 'Unreviewed', no_visit: 'No visit', missed_visit: 'Missed visit', uncertain: 'Uncertain' }

const validRecording = (event, reviews) =>
  typeof event?.id === 'string' && (event.review === null || Object.hasOwn(reviews, event.review)) &&
  typeof event?.clip === 'string' && typeof event.time === 'string'

const validEvent = event =>
  validRecording(event, reviews) &&
  Number.isFinite(event.start) && event.start >= 0 && Number.isFinite(event.end) && event.end > event.start

const validZone = zone =>
  Number.isFinite(zone?.observed_seconds) && zone.observed_seconds >= 0 && validCount(zone.visits) &&
  Array.isArray(zone.events) && zone.events.length <= zone.visits && zone.events.every(validEvent) &&
  Array.isArray(zone.no_visit_clips) && zone.no_visit_clips.every(clip => validRecording(clip, clipReviews))

const validDaily = (body, day) =>
  body?.day === day && Array.isArray(body.clips) && body.clips.every(validRow) &&
  validCount(body.total) && validCount(body.failed) && validCount(body.moved) && validCount(body.held) && typeof body.available === 'boolean' &&
  Array.isArray(body.outages) && body.outages.every(validOutage) &&
  body.zones !== null && typeof body.zones === 'object' && Object.values(body.zones).every(validZone)

const validOutage = span => Array.isArray(span) && span.length === 2 && span.every(t => !Number.isNaN(Date.parse(t)))

const duration = ms => {
  const minutes = Math.max(1, Math.round(ms / 60000))
  return minutes < 60 ? `${minutes} min` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`
}

const utcToday = () => new Date().toISOString().slice(0, 10)

async function fetchDaily(day, signal) {
  const res = await fetch(`/api/stream/heatmap?day=${encodeURIComponent(day)}`, { signal, cache: 'no-store' })
  if (!res.ok) throw new Error(`Heatmap request failed with status ${res.status}.`)
  const body = await res.json()
  if (!validDaily(body, day)) throw new Error('Heatmap response is not valid.')
  return body
}

function parse(text) {
  const rows = []
  text.split('\n').forEach((line, i) => {
    if (!line.trim()) return
    let row
    try {
      row = JSON.parse(line)
    } catch {
      throw new Error(`Line ${i + 1} is not valid JSON.`)
    }
    if (!validRow(row)) throw new Error(`Line ${i + 1} is not valid zone_visits.py output.`)
    rows.push(row)
  })
  return summarize(rows)
}

function summarize(rows) {
  // Count each clip once, using the last analysis.
  const clips = new Map(rows.map(row => [row.clip, row.samples]))
  const samples = [...clips.values()].flat()
  return {
    clips: clips.size,
    samples: samples.length,
    occupied: samples.filter(([, boxes]) => boxes.length > 0).length,
    points: samples.flatMap(([, boxes]) => boxes.map(([x1, , x2, y2]) => [(x1 + x2) / 2, y2])),
  }
}

function blur(grid, width, height, step, length) {
  const radius = Math.ceil(SIGMA * 3)
  const out = new Float32Array(grid.length)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x
      if (!grid[i]) continue
      const pos = step === 1 ? x : y
      for (let d = -radius; d <= radius; d++) {
        if (pos + d < 0 || pos + d >= length) continue
        out[i + d * step] += grid[i] * Math.exp(-(d * d) / (2 * SIGMA * SIGMA))
      }
    }
  }
  return out
}

function heatLayer(points, width, height) {
  let grid = new Float32Array(width * height)
  for (const [x, y] of points) {
    const col = Math.min(width - 1, Math.floor(x * width))
    const row = Math.min(height - 1, Math.floor(y * height))
    grid[row * width + col]++
  }
  grid = blur(grid, width, height, 1, width)
  grid = blur(grid, width, height, width, height)
  const peak = grid.reduce((a, b) => Math.max(a, b), 0)

  const layer = document.createElement('canvas')
  layer.width = width
  layer.height = height
  const ctx = layer.getContext('2d')
  const image = ctx.createImageData(width, height)
  grid.forEach((value, i) => {
    // Keep brief visits visible beside a favorite resting spot.
    const t = Math.sqrt(value / peak)
    const at = t * (STOPS.length - 1)
    const lower = Math.min(STOPS.length - 2, Math.floor(at))
    for (let c = 0; c < 3; c++) {
      image.data[i * 4 + c] = STOPS[lower][c] + (STOPS[lower + 1][c] - STOPS[lower][c]) * (at - lower)
    }
    image.data[i * 4 + 3] = Math.min(1, t * 1.8) * 225
  })
  ctx.putImageData(image, 0, 0)
  return layer
}

function draw(canvas, points, img) {
  // MJPEG can have a natural size before the stream finishes.
  const hasImage = img?.naturalWidth > 0 && img.naturalHeight > 0
  const ratio = hasImage ? img.naturalHeight / img.naturalWidth : 9 / 16
  canvas.width = CANVAS_W
  canvas.height = Math.round(CANVAS_W * ratio)

  const ctx = canvas.getContext('2d')
  ctx.fillStyle = '#1a1612'
  ctx.fillRect(0, 0, canvas.width, canvas.height)
  if (hasImage) {
    try {
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
      ctx.fillStyle = 'rgba(15, 13, 10, 0.6)'
      ctx.fillRect(0, 0, canvas.width, canvas.height)
    } catch (err) {
      if (err.name !== 'InvalidStateError') throw err
    }
  }
  ctx.imageSmoothingQuality = 'high'
  ctx.drawImage(
    heatLayer(points, GRID_W, Math.max(1, Math.round(GRID_W * ratio))),
    0, 0, canvas.width, canvas.height,
  )
}

function ZoneTrends({ day, names }) {
  const [open, setOpen] = useState(false)
  const [zone, setZone] = useState(names[0])
  const [periodic, setPeriodic] = useState(true)
  const [rows, setRows] = useState(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    const { signal } = controller
    setRows(null)
    setFailed(false)
    const load = async () => {
      try {
        const res = await fetch(`/api/stream/heatmap/trends?day=${day}&periodic=${periodic}`, { signal })
        if (!res.ok) throw new Error('Could not load trends')
        const week = await res.json()
        if (!Array.isArray(week) || !week.every(row => names.every(name => Number.isFinite(row.zones[name])))) {
          throw new Error('Zone list changed')
        }
        if (!signal.aborted) setRows(week)
      } catch {
        if (!signal.aborted) setFailed(true)
      }
    }
    load()
    return () => controller.abort()
  }, [day, open, periodic])

  return (
    <section className="heatmap-trends">
      <button type="button" className="camera-btn" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? 'Hide' : 'Show'} 7-day trends
      </button>
      {open && (
        <>
          <div className="heatmap-row heatmap-load">
            <select aria-label="Trend zone" className="camera-btn" value={zone} onChange={e => setZone(e.target.value)}>
              {names.map(name => <option key={name}>{name}</option>)}
            </select>
            <label>
              <input type="checkbox" checked={periodic} onChange={e => setPeriodic(e.target.checked)} /> Scheduled clips only
            </label>
          </div>
          {failed ? <p role="alert">Could not load trends. Refresh the heatmap to retry.</p> : !rows ? (
            <p role="status">Loading trends...</p>
          ) : (
            <table className="heatmap-zones">
              <caption>Share of sampled time in {zone}</caption>
              <thead>
                <tr><th>Day (UTC)</th><th>Clips used</th><th>Sampled</th><th>In zone</th></tr>
              </thead>
              <tbody>
                {rows.map(row => {
                  const seconds = row.sampled_seconds
                  const share = seconds ? row.zones[zone] / seconds : null
                  return (
                    <tr key={row.day}>
                      <th scope="row">{row.day.slice(5)}</th>
                      <td>{row.processed} / {row.total}</td>
                      <td>{seconds.toLocaleString()} s</td>
                      <td>{share === null ? 'No data' : (
                        <>
                          <progress aria-label={`Occupancy on ${row.day}`} value={share} max={1} />
                          {(100 * share).toFixed(1)}%
                        </>
                      )}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          )}
          <p className="heatmap-note">
            Pending and failed clips are excluded, and so are clips from a different camera view. Short samples may miss activity.
            {!periodic && ' Motion-triggered clips favor active periods.'}
          </p>
        </>
      )}
    </section>
  )
}

const measures = { feeding: 'Feeding', moving: 'Moving', motion: 'Motion' }

function DailyRoutine({ day }) {
  const [open, setOpen] = useState(false)
  const [data, setData] = useState(null)
  const [failed, setFailed] = useState(false)

  useEffect(() => {
    if (!open) return
    const controller = new AbortController()
    const { signal } = controller
    setData(null)
    setFailed(false)
    const load = async () => {
      try {
        const res = await fetch(`/api/predictions/activity?day=${day}`, { signal })
        if (!res.ok) throw new Error('Could not load activity')
        const body = await res.json()
        if (!signal.aborted) setData(body)
      } catch {
        if (!signal.aborted) setFailed(true)
      }
    }
    load()
    return () => controller.abort()
  }, [day, open])

  const changes = Object.entries(data?.changes ?? {})
  return (
    <section className="heatmap-trends">
      <button type="button" className="camera-btn" aria-expanded={open} onClick={() => setOpen(!open)}>
        {open ? 'Hide' : 'Show'} daily routine
      </button>
      {open && (
        <>
          {failed ? <p role="alert">Could not load the daily routine. Refresh the heatmap to retry.</p> : !data ? (
            <p role="status">Loading daily routine...</p>
          ) : (
            <>
              <p role="status">
                {!data.days[0].hours ? 'No usable hours on this day yet.'
                  : !data.changes ? `Not enough days to compare yet. ${data.compared} of 5 are ready.`
                  : !changes.length ? `No large change from the ${data.compared} earlier days compared.`
                  : `${changes.map(([name, side]) => `${measures[name]} is ${side === 'low' ? 'under half' : 'over double'} the usual`).join('. ')}. Compared with ${data.compared} earlier days.`}
              </p>
              <table className="heatmap-zones">
                <caption>Minutes per day, from the live model</caption>
                <thead>
                  <tr>
                    <th scope="col">Day (UTC)</th><th scope="col">Hours used</th><th scope="col">Feeding</th>
                    <th scope="col">Moving</th><th scope="col">Grooming</th><th scope="col">No rabbit</th>
                    <th scope="col">Motion</th>
                  </tr>
                </thead>
                <tbody>
                  {data.days.map(row => (
                    <tr key={row.day}>
                      <th scope="row">{row.day.slice(5)}</th>
                      <td>{row.hours} / 24</td>
                      {row.hours ? ['feeding', 'moving', 'grooming', 'unseen'].map(name => (
                        <td key={name}>{Math.round(row[name]).toLocaleString()}</td>
                      )) : <td colSpan={4}>No data</td>}
                      <td>{row.hours ? row.motion.toFixed(2) : ''}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
          <p className="heatmap-note">
            Days are compared over the hours both have. Hours observed for under 45 minutes are left out.
            No rabbit means the detector found none, which can hide a meal. The model makes mistakes and
            grooming is not compared.
          </p>
        </>
      )}
    </section>
  )
}

export default function Heatmap({ imageRef }) {
  const [day, setDay] = useState(utcToday)
  const [saving, setSaving] = useState(null)
  const [reviewError, setReviewError] = useState(null)
  const [reviewList, setReviewList] = useState('events')
  const [reviewFilter, setReviewFilter] = useState('all')
  const [expanded, setExpanded] = useState(null)
  const [daily, setDaily] = useState(null)
  const [data, setData] = useState(null)
  const [fileName, setFileName] = useState('') // set only while showing a local file
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const dialogRef = useRef(null)
  const inputRef = useRef(null)
  const pending = useRef(null)
  const canvasRef = useRef(null)

  useEffect(() => {
    if (data?.points.length) draw(canvasRef.current, data.points, imageRef?.current)
  }, [data, imageRef])

  useEffect(() => () => pending.current?.abort(), [])

  // Each load cancels the last one, so a late result cannot replace a newer view.
  const start = name => {
    pending.current?.abort()
    const controller = new AbortController()
    pending.current = controller
    setFileName(name)
    setReviewError(null)
    setExpanded(null)
    setDaily(null)
    setData(null)
    setError('')
    setLoading(true)
    return controller.signal
  }

  const loadDay = async value => {
    setDay(value)
    const signal = start('')
    if (!value || value > utcToday()) {
      setLoading(false)
      setError('Choose today or an earlier UTC date.')
      return
    }
    try {
      const { clips, total, failed, moved, held, available, zones, outages, tracked_from: trackedFrom } = await fetchDaily(value, signal)
      if (signal.aborted) return
      const summary = summarize(clips)
      setDaily({ total, failed, moved, held, available, zones, outages, trackedFrom, done: Math.min(total, summary.clips + failed + held) })
      setData(summary)
    } catch {
      if (!signal.aborted) setError('Could not load the heatmap for this day. Use Refresh to try again.')
    } finally {
      if (!signal.aborted) setLoading(false)
    }
  }

  const saveReview = async (name, id, review) => {
    setSaving(id)
    setReviewError(null)
    try {
      const res = await fetch(`/api/stream/heatmap/reviews/${id}?day=${day}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ review }),
      })
      if (!res.ok) {
        setReviewError({ id, message: res.status === 409 ? 'Visit changed. Refresh the heatmap.' : 'Review failed. Try again.' })
        return
      }
      const saved = await res.json()
      setDaily(current => {
        if (current !== daily) return current
        const zone = current.zones[name]
        const events = zone[reviewList].map(event => event.id === id ? { ...event, review: saved.review } : event)
        return { ...current, zones: { ...current.zones, [name]: { ...zone, [reviewList]: events } } }
      })
    } catch {
      setReviewError({ id, message: 'Could not confirm the review. Refresh to check.' })
    } finally {
      setSaving(null)
    }
  }

  const loadFile = async e => {
    const file = e.target.files[0]
    e.target.value = '' // lets the same file be picked again after a rerun
    if (!file) return
    const signal = start(file.name)
    try {
      if (file.size > MAX_BYTES) throw new Error('File is larger than 50 MB.')
      const text = await file.text()
      if (!signal.aborted) setData(parse(text))
    } catch (err) {
      if (!signal.aborted) setError(err.message || 'Could not read this file.')
    } finally {
      if (!signal.aborted) setLoading(false)
    }
  }

  const open = () => {
    dialogRef.current.showModal()
    loadDay(utcToday())
  }

  const zones = Object.entries(daily?.zones ?? {})
  const events = daily?.zones[expanded]?.[reviewList] ?? []
  const wholeClips = reviewList === 'no_visit_clips'
  const itemLabel = wholeClips ? 'clips' : 'visits'
  const options = wholeClips ? clipReviews : reviews
  const counts = Object.fromEntries(Object.keys(options).map(key => [key, 0]))
  const selectList = list => {
    setReviewList(list)
    setReviewFilter('all')
  }
  for (const event of events) counts[event.review ?? 'unreviewed']++
  const visibleEvents = reviewFilter === 'all'
    ? events
    : events.filter(event => (event.review ?? 'unreviewed') === reviewFilter)

  return (
    <>
      <button type="button" className="camera-btn" onClick={open}>
        View heatmap
      </button>

      <dialog
        ref={dialogRef}
        className="camera-dialog heatmap-dialog"
        aria-labelledby="heatmap-title"
        onClose={() => pending.current?.abort()}
      >
        <div className="heatmap-row">
          <h2 id="heatmap-title">Rabbit heatmap</h2>
          <button type="button" className="camera-btn" onClick={() => dialogRef.current.close()}>
            Close
          </button>
        </div>

        <div className="heatmap-row heatmap-load heatmap-day">
          <label htmlFor="heatmap-day">Day (UTC)</label>
          <input
            id="heatmap-day"
            type="date"
            value={day}
            max={utcToday()}
            disabled={saving !== null}
            onChange={e => loadDay(e.target.value)}
          />
          <button type="button" className="camera-btn" disabled={saving !== null} onClick={() => loadDay(day)}>
            {fileName ? 'Show day' : 'Refresh'}
          </button>
        </div>

        <div className="heatmap-row heatmap-load">
          <button type="button" className="camera-btn" onClick={() => inputRef.current.click()}>
            Load JSONL
          </button>
          <span className="heatmap-file">
            {fileName
              ? `Local file: ${fileName}`
              : 'Or choose output from zone_visits.py. It stays in this browser.'}
          </span>
          {/* No `accept`: phones can gray out .jsonl as an unknown type. */}
          <input ref={inputRef} type="file" hidden onChange={loadFile} />
        </div>

        {error && <p className="heatmap-error" role="alert">{error}</p>}

        <div role="status">
          {loading && <p className="heatmap-counts">Loading heatmap...</p>}
          {daily && !daily.available && (
            <p className="heatmap-counts">No detector is available, so clips cannot be processed.</p>
          )}
          {daily?.total === 0 && daily.available && (
            <p className="heatmap-counts">No clips for this day.</p>
          )}
          {daily?.total > 0 && (
            <p className="heatmap-counts">
              {daily.done.toLocaleString()} of {daily.total.toLocaleString()}{' '}
              {daily.total === 1 ? 'clip' : 'clips'} processed
              {daily.failed > 0 && `, including ${daily.failed.toLocaleString()} failed`}.
              {daily.available && daily.done < daily.total && ' Use Refresh to check for more.'}
            </p>
          )}
          {daily && (
            <p className="heatmap-counts">
              {!daily.trackedFrom ? 'Camera outages were not tracked on this day.'
                : daily.outages.length === 0 ? 'No camera outages recorded'
                : `Camera offline for ${duration(daily.outages.reduce((ms, [a, b]) => ms + Date.parse(b) - Date.parse(a), 0))}: ${
                  daily.outages.map(span => span.map(t => t.slice(11, 16)).join(' to ')).join(', ')} UTC`}
              {daily.trackedFrom && (daily.trackedFrom.slice(11, 16) === '00:00' ? '.' : `. Tracking began at ${daily.trackedFrom.slice(11, 16)} UTC.`)}
            </p>
          )}
          {daily?.moved > 0 && (
            <p className="heatmap-counts">
              Zone stats skip {daily.moved.toLocaleString()} {daily.moved === 1 ? 'clip' : 'clips'} recorded
              from a different camera view. If the camera moved, check the zones and save them again.
            </p>
          )}
          {daily?.held > 0 && (
            <p className="heatmap-counts">
              Counts include {daily.held.toLocaleString()} holdout {daily.held === 1 ? 'clip' : 'clips'}.
              Their recordings, reviews and heatmap positions are hidden.
            </p>
          )}
          {data && (fileName || data.clips > 0) && (
            <p className="heatmap-counts">
              {data.samples.toLocaleString()} {data.samples === 1 ? 'sample' : 'samples'} from{' '}
              {data.clips.toLocaleString()} {data.clips === 1 ? 'clip' : 'clips'}
              {data.points.length > 0
                ? `. Rabbits detected in ${data.occupied.toLocaleString()} samples, none detected in ${(data.samples - data.occupied).toLocaleString()}.`
                : data.clips > 0 ? '. No rabbits detected.' : '. The file has no results.'}
            </p>
          )}
        </div>

        {daily?.total > 0 && (
          <progress
            className="heatmap-progress"
            value={daily.done}
            max={daily.total}
            aria-label="Clips processed"
          />
        )}

        {data?.points.length > 0 && (
          <>
            <canvas
              ref={canvasRef}
              className="heatmap-canvas"
              role="img"
              aria-label="Heatmap of detected rabbit positions in the camera frame"
            />
            <div className="heatmap-legend">
              <span>Less</span>
              <span className="heatmap-scale" style={{ background: LEGEND }} />
              <span>More</span>
            </div>
          </>
        )}

        {daily && zones.length === 0 && data?.clips > 0 && (
          <p className="heatmap-counts">No zone stats for this day.</p>
        )}

        {zones.length > 0 && (
          <table className="heatmap-zones">
            <caption>Zone stats for {day} (UTC)</caption>
            <thead>
              <tr>
                <th scope="col">Zone</th>
                <th scope="col">Sampled seconds</th>
                <th scope="col">Visits</th>
              </tr>
            </thead>
            <tbody>
              {zones.map(([name, zone]) => (
                <React.Fragment key={name}>
                  <tr>
                    <th scope="row">{name}</th>
                    <td>{zone.observed_seconds.toLocaleString()}</td>
                    <td>
                      {zone.events.length || zone.no_visit_clips.length ? (
                        <button
                          type="button"
                          className="camera-btn"
                          aria-expanded={expanded === name}
                          aria-label={`Recordings for ${name}, ${zone.visits} visits`}
                          onClick={() => {
                            setExpanded(expanded === name ? null : name)
                            selectList(zone.events.length ? 'events' : 'no_visit_clips')
                          }}
                        >
                          {zone.visits.toLocaleString()} {expanded === name ? '▴' : '▾'}
                        </button>
                      ) : zone.visits.toLocaleString()}
                    </td>
                  </tr>
                  {expanded === name && (
                    <tr>
                      <td colSpan={3}>
                        {zone.no_visit_clips.length > 0 && (
                          <div className="heatmap-visits">
                            {zone.events.length > 0 && (
                              <label>
                                <input type="checkbox" checked={wholeClips}
                                  onChange={e => selectList(e.target.checked ? 'no_visit_clips' : 'events')} />
                                Show clips without detected visits ({zone.no_visit_clips.length})
                              </label>
                            )}
                            {wholeClips && <p>Watch the full clip. Choose Missed visit if a rabbit visited {name} at least once.</p>}
                          </div>
                        )}
                        <div className="heatmap-row heatmap-filter">
                          <span role="status">{events.length - counts.unreviewed} of {events.length} reviewed</span>
                          <select
                            className="camera-btn"
                            aria-label={`Filter ${itemLabel} for ${name} by review`}
                            value={reviewFilter}
                            onChange={e => setReviewFilter(e.target.value)}
                          >
                            <option value="all">All {itemLabel} ({events.length})</option>
                            {Object.entries(options).map(([value, label]) => (
                              <option key={value} value={value}>{label} ({counts[value]})</option>
                            ))}
                          </select>
                        </div>
                        <div className="heatmap-visits">
                          <p>Reviews leave detector totals unchanged. Clip times are UTC. Links open in a new tab.</p>
                          {!visibleEvents.length && <p role="status">No {itemLabel} match this filter.</p>}
                          {visibleEvents.map(({ id, clip, time, start, end, review }) => (
                            <div className="heatmap-visit" key={id}>
                              <a href={`/recordings/${encodeURIComponent(clip)}#t=${start ?? 0}`}
                                 target="_blank" rel="noopener noreferrer">
                                <span>Play {time}</span>
                                <span>{wholeClips ? 'Full clip' : `${start.toFixed(1)} to ${end.toFixed(1)} s`}</span>
                              </a>
                              <select
                                className="camera-btn"
                                aria-label={`Review ${name} at ${time}, ${wholeClips ? 'full clip' : `${start} seconds`}`}
                                value={review ?? 'unreviewed'}
                                disabled={saving !== null}
                                onChange={e => saveReview(name, id, e.target.value)}
                              >
                                {Object.entries(options).map(([value, label]) => (
                                  <option key={value} value={value}>
                                    {saving === id && value === (review ?? 'unreviewed') ? 'Saving...' : label}
                                  </option>
                                ))}
                              </select>
                              {reviewError?.id === id && <span role="alert" className="heatmap-error">{reviewError.message}</span>}
                            </div>
                          ))}
                        </div>
                      </td>
                    </tr>
                  )}
                </React.Fragment>
              ))}
            </tbody>
          </table>
        )}

        {daily && <DailyRoutine day={day} />}

        {zones.length > 0 && <ZoneTrends day={day} names={Object.keys(daily.zones)} />}

        {daily && (
          <p className="heatmap-note">
            Each clip starts a new visit count, even if a rabbit stayed in place between clips.
            Sampled seconds count only detected time in recorded visits. Overlapping zones can
            count the same time.
          </p>
        )}

        <p className="heatmap-note">
          Only use clips recorded from the camera's current angle, or positions won't line up.
          Brighter colors mark more detections in the sampled clips.
        </p>
      </dialog>

      <style>{`
        .heatmap-row {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
        }
        .heatmap-load { justify-content: flex-start; margin-top: 12px; }
        .heatmap-file {
          min-width: 0;
          overflow-wrap: anywhere;
          color: var(--text-secondary);
          font-size: 11px;
        }
        .heatmap-error { margin-top: 12px; color: var(--red); font-size: 12px; }
        .heatmap-counts { margin-top: 12px; font-size: 12px; }
        .heatmap-day { flex-wrap: wrap; font-size: 12px; }
        .heatmap-day input { min-width: 0; padding: 6px; font: inherit; }
        .heatmap-progress { display: block; width: 100%; height: 8px; margin-top: 8px; }
        .heatmap-zones {
          width: 100%;
          margin-top: 12px;
          border-collapse: collapse;
          font-size: 12px;
        }
        .heatmap-zones caption { padding-bottom: 4px; text-align: left; font-weight: 600; }
        .heatmap-zones th, .heatmap-zones td {
          padding: 4px 8px 4px 0;
          border-bottom: 1px solid var(--border);
          text-align: right;
          font-weight: 400;
        }
        .heatmap-zones th:first-child { text-align: left; overflow-wrap: anywhere; }
        .heatmap-zones thead th { color: var(--text-secondary); font-size: 11px; }

        .heatmap-trends { margin-top: 12px; font-size: 12px; }
        .heatmap-trends .heatmap-load { flex-wrap: wrap; }
        .heatmap-trends select { max-width: 100%; }
        .heatmap-trends caption { overflow-wrap: anywhere; }
        .heatmap-trends progress { width: clamp(30px, 10vw, 120px); margin-right: 6px; accent-color: var(--accent); }
        .heatmap-trends td { font-variant-numeric: tabular-nums; white-space: nowrap; }
        .heatmap-filter { flex-wrap: wrap; gap: 4px; }
        .heatmap-visits { max-height: 240px; overflow-y: auto; text-align: left; }
        .heatmap-visits p { color: var(--text-secondary); margin: 6px 0; }
        .heatmap-visit {
          display: flex;
          align-items: center;
          flex-wrap: wrap;
          gap: 4px 12px;
          border-top: 1px solid var(--border);
        }
        .heatmap-visit select { min-height: 44px; }
        .heatmap-visits a {
          flex: 1 0 110px;
          display: flex;
          flex-wrap: wrap;
          gap: 4px;
          justify-content: space-between;
          padding: 12px 4px;
          color: inherit;
          font-variant-numeric: tabular-nums;
        }

        .heatmap-canvas {
          display: block;
          width: 100%;
          height: auto;
          margin-top: 8px;
          border: 1px solid var(--border);
          border-radius: var(--radius);
        }
        .heatmap-legend {
          display: flex;
          align-items: center;
          gap: 8px;
          margin-top: 8px;
          color: var(--text-secondary);
          font-size: 11px;
        }
        .heatmap-scale { width: 120px; height: 8px; border-radius: 99px; }
        .heatmap-note {
          margin-top: 12px;
          color: var(--text-secondary);
          font-size: 11px;
          line-height: 1.5;
        }

        @media (max-width: 640px), (pointer: coarse) {
          .heatmap-dialog { padding: 12px; }
          .heatmap-day input { min-height: 44px; font-size: 16px; } /* 16px stops iOS zooming on focus */
        }
      `}</style>
    </>
  )
}
