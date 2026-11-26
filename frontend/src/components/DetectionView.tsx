import { useEffect, useMemo, useRef, useState } from 'react'
import { binColor, detColor, detLabelFr, pct, type DetectionResult } from '../types'

interface Props {
  result: DetectionResult | null
  previewUrl: string | null
  loading: boolean
  error: string | null
}

const MAX_SIDE = 640

/** Résultat de la détection YOLO : image + boîtes colorées par classe, seuil réglable, résumé par bac. */
export default function DetectionView({ result, previewUrl, loading, error }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [img, setImg] = useState<HTMLImageElement | null>(null)
  const [threshold, setThreshold] = useState(0.25)

  useEffect(() => {
    if (!previewUrl) return
    const el = new Image()
    el.onload = () => setImg(el)
    el.src = previewUrl
  }, [previewUrl])

  const boxes = useMemo(() => (result?.detection.detections ?? []).filter((d) => d.confidence >= threshold), [result, threshold])

  const bins = useMemo(() => {
    const out: Record<string, number> = {}
    boxes.forEach((b) => (out[b.bin] = (out[b.bin] ?? 0) + 1))
    return Object.entries(out).sort((a, b) => b[1] - a[1])
  }, [boxes])

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx || !img) return
    const scale = Math.min(1, MAX_SIDE / Math.max(img.naturalWidth, img.naturalHeight))
    canvas.width = Math.round(img.naturalWidth * scale)
    canvas.height = Math.round(img.naturalHeight * scale)
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height)
    ctx.font = 'bold 14px system-ui, sans-serif'
    boxes.forEach((d) => {
      const [x0, y0, x1, y1] = d.box_normalized
      const [px0, py0, px1, py1] = [x0 * canvas.width, y0 * canvas.height, x1 * canvas.width, y1 * canvas.height]
      const color = detColor(d.label)
      ctx.lineWidth = 3
      ctx.strokeStyle = color
      ctx.strokeRect(px0, py0, px1 - px0, py1 - py0)
      const text = `${detLabelFr(d.label)} ${(d.confidence * 100).toFixed(0)}%`
      const tw = ctx.measureText(text).width
      const ty = py0 >= 22 ? py0 - 22 : py0
      ctx.fillStyle = color
      ctx.fillRect(px0 - 1.5, ty, tw + 10, 22)
      ctx.fillStyle = '#fff'
      ctx.fillText(text, px0 + 4, ty + 16)
    })
  }, [img, boxes])

  if (error) return <div className="rounded-xl bg-red-50 text-red-700 p-4 text-sm">{error}</div>
  if (!previewUrl)
    return (
      <div className="h-full min-h-64 flex flex-col items-center justify-center text-center text-slate-500 gap-2">
        <span className="text-4xl">🎯</span>
        <p className="font-medium">Détection multi-objets (YOLO)</p>
        <p className="text-sm">Chaque déchet de la photo est localisé et associé à son bac de tri.</p>
      </div>
    )

  return (
    <div className="space-y-4">
      <div className="relative">
        <canvas ref={canvasRef} className="w-full rounded-xl bg-slate-100" />
        {loading && (
          <div className="absolute inset-0 flex items-center justify-center bg-white/60 rounded-xl text-sm font-medium">
            Détection en cours…
          </div>
        )}
      </div>

      {result && (
        <>
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h2 className="text-lg font-semibold">
              {boxes.length} objet{boxes.length > 1 ? 's' : ''} détecté{boxes.length > 1 ? 's' : ''}
            </h2>
            <label className="flex items-center gap-2 text-sm min-w-52">
              Seuil {pct(threshold, 0)}
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.05}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="flex-1 accent-eco-600"
              />
            </label>
          </div>

          {bins.length > 0 && (
            <div className="flex flex-wrap gap-2">
              {bins.map(([bin, n]) => (
                <span key={bin} className={`px-2.5 py-1 rounded-full text-xs font-semibold ${binColor(bin)}`}>
                  {bin} × {n}
                </span>
              ))}
            </div>
          )}

          <ul className="divide-y divide-slate-100 text-sm">
            {boxes.map((d, i) => (
              <li key={i} className="flex items-center justify-between py-1.5">
                <span className="flex items-center gap-2">
                  <span className="w-3 h-3 rounded-sm" style={{ background: detColor(d.label) }} />
                  {detLabelFr(d.label)}
                </span>
                <span className="text-slate-500">{d.bin}</span>
                <span className="font-mono">{pct(d.confidence)}</span>
              </li>
            ))}
          </ul>

          <p className="text-xs text-slate-500">
            Inférence {result.latency.inferenceMs.toFixed(1)} ms · serveur {result.latency.serverTotalMs?.toFixed(1) ?? '—'} ms ·
            aller-retour {result.latency.clientMs.toFixed(0)} ms · détecteur v{result.detection.model_version}
          </p>
        </>
      )}
    </div>
  )
}
