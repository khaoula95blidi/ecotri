import { useEffect, useRef, useState } from 'react'

interface Props {
  /** live = true pour les frames du flux continu (prédiction seule, sans Grad-CAM) */
  onFrame: (file: File, live: boolean) => void
}

export default function Webcam({ onFrame }: Props) {
  const videoRef = useRef<HTMLVideoElement>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const onFrameRef = useRef(onFrame)
  const [active, setActive] = useState(false)
  const [live, setLive] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    onFrameRef.current = onFrame
  }, [onFrame])

  const capture = (isLive: boolean) => {
    const v = videoRef.current
    if (!v || !v.videoWidth) return
    const canvas = document.createElement('canvas')
    canvas.width = v.videoWidth
    canvas.height = v.videoHeight
    canvas.getContext('2d')?.drawImage(v, 0, 0)
    canvas.toBlob(
      (blob) => blob && onFrameRef.current(new File([blob], 'webcam.jpg', { type: 'image/jpeg' }), isLive),
      'image/jpeg',
      0.9,
    )
  }

  // Flux continu : une capture par seconde
  useEffect(() => {
    if (!live) return
    const id = setInterval(() => capture(true), 1000)
    return () => clearInterval(id)
  }, [live])

  // Coupe la caméra au démontage du composant
  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), [])

  const start = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 },
      })
      streamRef.current = stream
      if (videoRef.current) videoRef.current.srcObject = stream
      setActive(true)
      setError(null)
    } catch {
      setError("Impossible d'accéder à la caméra (autorisation refusée ou HTTPS requis).")
    }
  }

  const stop = () => {
    setLive(false)
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    setActive(false)
  }

  return (
    <div className="space-y-3">
      <div className="relative aspect-video bg-slate-900 rounded-2xl overflow-hidden">
        <video ref={videoRef} autoPlay playsInline muted className="w-full h-full object-cover" />
        {!active && (
          <div className="absolute inset-0 flex items-center justify-center text-slate-300 text-sm">Caméra inactive</div>
        )}
        {live && (
          <span className="absolute top-3 left-3 flex items-center gap-2 bg-red-600 text-white text-xs font-semibold px-2 py-1 rounded-full">
            <span className="w-2 h-2 rounded-full bg-white animate-pulse" /> LIVE
          </span>
        )}
      </div>
      {error && <p className="text-sm text-red-600">{error}</p>}
      <div className="flex flex-wrap gap-2">
        {!active ? (
          <button type="button" className="btn-primary" onClick={start}>
            Activer la caméra
          </button>
        ) : (
          <>
            <button type="button" className="btn-primary" onClick={() => capture(false)}>
              📸 Capturer &amp; analyser
            </button>
            <button type="button" className="btn-secondary" onClick={() => setLive((l) => !l)}>
              {live ? '⏹ Arrêter le flux' : '▶ Inférence continue'}
            </button>
            <button type="button" className="btn-secondary" onClick={stop}>
              Couper
            </button>
          </>
        )}
      </div>
    </div>
  )
}
