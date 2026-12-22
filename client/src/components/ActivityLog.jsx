import React from 'react'
import { LABEL_META } from '../labels.js'

export default function ActivityLog({ events, paused, failed, stale }) {
  const today = new Date().toDateString()
  return (
    <section className="activity-log">
      <h2>Recent activity</h2>
      {failed ? <p role="alert">Couldn’t update predictions. Retrying…</p>
        : paused ? <p>Predictions paused.{events.length > 0 && ' Previous activity appears below.'}</p>
        : stale ? <p role="status">Predictions stopped updating. Previous activity appears below.</p>
        : !events.length && <p>No behavior predictions yet.</p>}
      <ol className="log-body">
        {events.map(({ time, label, confidence }, i) => {
          const meta = LABEL_META[label.replace(/^ml_/, '')]
          const date = new Date(time)
          return (
            <li key={`${time}-${i}`}>
              <span className="entry-dot" style={{ background: meta?.color }} />
              <span>{meta?.short ?? label}</span>
              {confidence != null && <span className="entry-level" title="Prediction confidence">{confidence}%</span>}
              <time dateTime={time} title={date.toLocaleString()}>
                {date.toDateString() === today ? date.toLocaleTimeString([], { hour: 'numeric', minute: '2-digit', second: '2-digit' })
                  : date.toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })}
              </time>
            </li>
          )
        })}
      </ol>
      <style>{`
        .col-side > section {
          font: 14px/1.5 var(--ui);
          background: var(--bg-surface);
          border: 1px solid var(--border);
          border-radius: var(--radius-lg);
          overflow: hidden;
          min-width: 0;
        }
        .col-side h2 { font: 600 20px var(--font-display); padding: 16px 18px; }
        .col-side p { padding: 12px 18px 20px; color: var(--text-secondary); }
        .log-body { max-height: 210px; overflow-y: auto; }
        .log-body li {
          display: flex;
          align-items: center;
          gap: 10px;
          padding: 10px 0;
          margin: 0 18px;
          border-top: 1px solid var(--border);
        }
        .entry-dot { width: 8px; height: 8px; border-radius: 50%; background: var(--accent); }
        .entry-level, .log-body time { font-size: 12px; color: var(--text-muted); font-variant-numeric: tabular-nums; }
        .log-body time { margin-left: auto; }
      `}</style>
    </section>
  )
}
