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

function parse(text) {
  // Count each clip once, using the last analysis.
  const clips = new Map()
  text.split('\n').forEach((line, i) => {
    if (!line.trim()) return
    let row
    try {
      row = JSON.parse(line)
    } catch {
      throw new Error(`Line ${i + 1} is not valid JSON.`)
    }
    if (typeof row?.clip !== 'string' || !Array.isArray(row.samples) || !row.samples.every(validSample)) {
      throw new Error(`Line ${i + 1} is not valid zone_visits.py output.`)
    }
    clips.set(row.clip, row.samples)
  })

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

export default function Heatmap({ imageRef }) {
  const [data, setData] = useState(null)
  const [fileName, setFileName] = useState('')
  const [error, setError] = useState('')
  const dialogRef = useRef(null)
  const inputRef = useRef(null)
  const pending = useRef(null)
  const canvasRef = useRef(null)

  useEffect(() => {
    if (data?.points.length) draw(canvasRef.current, data.points, imageRef?.current)
  }, [data, imageRef])

  const load = async e => {
    const file = e.target.files[0]
    e.target.value = '' // lets the same file be picked again after a rerun
    if (!file) return
    pending.current = file
    setFileName(file.name)
    setData(null)
    setError('')
    try {
      if (file.size > MAX_BYTES) throw new Error('File is larger than 50 MB.')
      const text = await file.text()
      if (pending.current === file) setData(parse(text))
    } catch (err) {
      if (pending.current === file) setError(err.message || 'Could not read this file.')
    }
  }

  return (
    <>
      <button type="button" className="camera-btn" onClick={() => dialogRef.current.showModal()}>
        View heatmap
      </button>

      <dialog ref={dialogRef} className="camera-dialog heatmap-dialog" aria-labelledby="heatmap-title">
        <div className="heatmap-row">
          <h2 id="heatmap-title">Rabbit heatmap</h2>
          <button type="button" className="camera-btn" onClick={() => dialogRef.current.close()}>
            Close
          </button>
        </div>

        <div className="heatmap-row heatmap-load">
          <button type="button" className="camera-btn" onClick={() => inputRef.current.click()}>
            Load JSONL
          </button>
          <span className="heatmap-file">
            {fileName || 'Choose output from zone_visits.py. It stays in this browser.'}
          </span>
          {/* No `accept`: phones can gray out .jsonl as an unknown type. */}
          <input ref={inputRef} type="file" hidden onChange={load} />
        </div>

        {error && <p className="heatmap-error" role="alert">{error}</p>}

        {data && (
          <p className="heatmap-counts" role="status">
            {data.samples.toLocaleString()} {data.samples === 1 ? 'sample' : 'samples'} from{' '}
            {data.clips.toLocaleString()} {data.clips === 1 ? 'clip' : 'clips'}
            {data.points.length > 0
              ? `. Rabbits detected in ${data.occupied.toLocaleString()} samples.`
              : data.clips > 0 ? '. No rabbits detected' : '. The file has no results'}
          </p>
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
        }
      `}</style>
    </>
  )
}
