import React, { useEffect, useRef, useState } from 'react'

// Hundreds of WebM decoders can freeze the page. Keep only nearby clips loaded.
export default function ClipPreview({ filename, controls = false }) {
  const holder = useRef(null)
  const [nearby, setNearby] = useState(false)

  useEffect(() => {
    const observer = new IntersectionObserver(
      ([entry]) => setNearby(entry.isIntersecting),
      { rootMargin: '300px' },
    )
    observer.observe(holder.current)
    return () => observer.disconnect()
  }, [])

  return (
    <div className="clip-preview" ref={holder} style={{ aspectRatio: '16 / 9' }}>
      {nearby && (
        <video muted playsInline controls={controls} preload="metadata"
          src={`/recordings/${encodeURIComponent(filename)}${controls ? '' : '#t=0.5'}`} />
      )}
    </div>
  )
}
