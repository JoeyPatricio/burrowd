import React, { useEffect, useState } from 'react'
import { LABEL_COLOR, LABEL_NAME } from '../labels.js'

export default function TrainingStudio() {
  const [info, setInfo] = useState(null)
  const [error, setError] = useState(null)

  useEffect(() => {
    fetch('/api/model')
      .then(async r => {
        const data = await r.json()
        if (!r.ok) throw new Error(data.error || 'Could not load model info')
        return data
      })
      .then(setInfo)
      .catch(() => setError('Could not load model info'))
  }, [])

  const labels = info?.labels ?? []

  return (
    <div className="training-studio">
      <h1 className="ts-title">Behavior model</h1>
      <p className="ts-subtitle">Training runs offline using clips from Label Studio. Only models that pass evaluation appear here.</p>
      {error && <div role="alert" className="ts-error">{error}</div>}
      {!info && !error && <p role="status">Checking deployment…</p>}

      {labels.length > 0 && (
        <div className="ts-info-row">
          {labels.map(l => (
            <div key={l} className="ts-label-chip" style={{ borderColor: LABEL_COLOR[l], color: LABEL_COLOR[l] }}>
              {LABEL_NAME[l] ?? l}
            </div>
          ))}
        </div>
      )}

      {info?.exists ? (
        <div className="ts-metrics">
          <div className="ts-metrics-header">Deployed model</div>
          <div className="ts-metric-card">
            <div className="ts-metric-val">{new Date(info.savedAt).toLocaleString()}</div>
            <div className="ts-metric-label">Model files updated</div>
          </div>
          {typeof info.cvMacroF1 === 'number' && (
            <div className="ts-metric-card">
              <div className="ts-metric-val">{info.cvMacroF1.toFixed(3)}</div>
              <div className="ts-metric-label">Pooled OOF macro-F1</div>
            </div>
          )}
          {typeof info.window === 'number' && (
            <div className="ts-metric-card">
              <div className="ts-metric-val">{info.window}</div>
              <div className="ts-metric-label">Frames per window</div>
            </div>
          )}
        </div>
      ) : info && !error ? (
        <div className="ts-note">No behavior model deployed. You can still record and label clips.</div>
      ) : null}

      <style>{`
        .training-studio {
          display: flex;
          flex-direction: column;
          gap: 14px;
          width: min(92%, 1480px);
          padding: 24px 0;
          font: 14px/1.6 var(--ui);
          margin: 0 auto;
        }

        .ts-title { font: 600 24px var(--font-display); }
        .ts-subtitle { color: var(--text-secondary); }
        .ts-note {
          background: var(--bg-card);
          border: 1px solid var(--border);
          border-radius: var(--radius);
          padding: 12px 14px;
          font-size: 14px;
          color: var(--text-secondary);
          line-height: 1.5;
        }
        .ts-error {
          color: var(--red, #ff6b6b);
          font-size: 14px;
        }

        .ts-info-row {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
        }
        .ts-label-chip {
          font-size: 14px;
          padding: 2px 8px;
          border: 1px solid;
          border-radius: 99px;
          font-family: var(--font-display);
        }

        .ts-metrics {
          background: var(--bg-card);
          border: 1px solid var(--border);
          border-radius: var(--radius);
          padding: 14px;
          display: flex;
          flex-direction: column;
          gap: 12px;
        }
        .ts-metrics-header {
          font-family: var(--font-display);
          font-size: 13px;
          color: var(--text-secondary);
        }
        .ts-metric-card {
          background: var(--bg-surface);
          border: 1px solid var(--border);
          border-radius: var(--radius);
          padding: 10px 16px;
          min-width: 100px;
        }
        .ts-metric-val {
          font-size: 18px;
          font-family: var(--font-display);
          color: var(--accent);
        }
        .ts-metric-label { font-size: 13px; color: var(--text-muted); margin-top: 2px; }
      `}</style>
    </div>
  )
}
