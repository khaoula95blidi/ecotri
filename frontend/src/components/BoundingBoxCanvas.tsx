import { useEffect, useRef, useState } from 'react'
import { classColor, labelFr, type ExplainResponse } from '../types'

interface Props {
  imageUrl: string
  explanation: ExplainResponse
}

const SIZE = 512

/** Palette "jet" : v in [0,1] -> [r,g,b] */
function jet(v: number): [number, number, number] {
  const c = (x: number) => Math.round(Math.min(1, Math.max(0, 1.5 - Math.abs(4 * v - x))) * 255)
  return [c(3), c(2), c(1)]
}

/**
 * Rendu canvas côté client :
 *  1. image recadrée exactement comme l'entrée du modèle (center-crop carré)
 *  2. carte Grad-CAM colorisée (opacité réglable)
 *  3. boîte englobante dérivée de la carte (localisation faiblement supervisée),
 *     couleur distincte par classe + label + score
 */
export default function BoundingBoxCanvas({ imageUrl, explanation }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const [showHeatmap, setShowHeatmap] = useState(true)
  const [showBox, setShowBox] = useState(true)
  const [opacity, setOpacity] = useState(0.45)
  const [img, setImg] = useState<HTMLImageElement | null>(null)

  useEffect(() => {
    const el = new Image()
    el.onload = () => setImg(el)
    el.src = imageUrl
  }, [imageUrl])

  useEffect(() => {
    const canvas = canvasRef.current
    const ctx = canvas?.getContext('2d')
    if (!canvas || !ctx || !img) return
    ctx.clearRect(0, 0, SIZE, SIZE)

    // 1. même zone que le prétraitement du modèle (Resize 256 + CenterCrop 224)
    const side = Math.min(img.naturalWidth, img.naturalHeight) * explanation.crop_fraction
    const sx = (img.naturalWidth - side) / 2
    const sy = (img.naturalHeight - side) / 2
    ctx.drawImage(img, sx, sy, side, side, 0, 0, SIZE, SIZE)

    // 2. heatmap Grad-CAM (grille N x N agrandie avec lissage)
    if (showHeatmap && explanation.cam.length) {
      const n = explanation.cam.length
      const off = document.createElement('canvas')
      off.width = n
      off.height = n
      const octx = off.getContext('2d')!
      const data = octx.createImageData(n, n)
      explanation.cam.forEach((row, y) =>
        row.forEach((v, x) => {
          const [r, g, b] = jet(v)
          const i = (y * n + x) * 4
          data.data.set([r, g, b, 255], i)
        }),
      )
      octx.putImageData(data, 0, 0)
      ctx.save()
      ctx.globalAlpha = opacity
      ctx.imageSmoothingEnabled = true
      ctx.imageSmoothingQuality = 'high'
      ctx.drawImage(off, 0, 0, SIZE, SIZE)
      ctx.restore()
    }

    // 3. boîte englobante + étiquette
    if (showBox && explanation.bbox) {
      const [x0, y0, x1, y1] = explanation.bbox.map((v) => v * SIZE)
      const color = classColor(explanation.predicted_class)
      const text = `${labelFr(explanation.predicted_class)} ${(explanation.confidence * 100).toFixed(0)}%`
      ctx.lineWidth = 3
      ctx.strokeStyle = color
      ctx.strokeRect(x0, y0, x1 - x0, y1 - y0)
      ctx.font = 'bold 15px system-ui, sans-serif'
      const tw = ctx.measureText(text).width
      const ty = y0 >= 24 ? y0 - 24 : y0
      ctx.fillStyle = color
      ctx.fillRect(x0 - 1.5, ty, tw + 12, 24)
      ctx.fillStyle = '#fff'
      ctx.fillText(text, x0 + 5, ty + 17)
    }
  }, [img, explanation, showHeatmap, showBox, opacity])

  const download = () => {
    const a = document.createElement('a')
    a.href = canvasRef.current!.toDataURL('image/png')
    a.download = `ecotri-${explanation.predicted_class}.png`
    a.click()
  }

  return (
    <div className="space-y-2">
      <canvas ref={canvasRef} width={SIZE} height={SIZE} className="w-full aspect-square rounded-xl bg-slate-100" />
      <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-sm">
        <label className="flex items-center gap-1.5">
          <input type="checkbox" checked={showHeatmap} onChange={(e) => setShowHeatmap(e.target.checked)} />
          Heatmap
        </label>
        <label className="flex items-center gap-1.5">
          <input type="checkbox" checked={showBox} onChange={(e) => setShowBox(e.target.checked)} />
          Boîte
        </label>
        <label className="flex items-center gap-2 flex-1 min-w-40">
          Opacité
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={opacity}
            onChange={(e) => setOpacity(Number(e.target.value))}
            className="flex-1 accent-eco-600"
          />
        </label>
        <button type="button" className="text-eco-700 hover:underline" onClick={download}>
          ⬇ PNG
        </button>
      </div>
      <p className="text-xs text-slate-500">
        Zones rouges = régions qui ont le plus influencé la décision. La boîte entoure la zone où l'activation Grad-CAM dépasse 50
        % (localisation faiblement supervisée).
      </p>
    </div>
  )
}
