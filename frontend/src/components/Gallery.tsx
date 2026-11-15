import { useState } from 'react'
import { labelFr } from '../types'

interface Props {
  classes: string[]
  onFile: (file: File) => void
}

/** Galerie d'exemples : public/samples/<classe>.jpg (générés par scripts/make_samples.py). */
export default function Gallery({ classes, onFile }: Props) {
  const [missing, setMissing] = useState<Set<string>>(new Set())

  const pick = async (cls: string) => {
    const blob = await (await fetch(`/samples/${cls}.jpg`)).blob()
    onFile(new File([blob], `${cls}.jpg`, { type: blob.type || 'image/jpeg' }))
  }

  return (
    <div>
      <div className="grid grid-cols-3 sm:grid-cols-4 gap-3">
        {classes
          .filter((cls) => !missing.has(cls))
          .map((cls) => (
            <button
              key={cls}
              type="button"
              onClick={() => pick(cls)}
              className="group relative aspect-square overflow-hidden rounded-xl ring-1 ring-slate-200 hover:ring-2 hover:ring-eco-500 transition"
            >
              <img
                src={`/samples/${cls}.jpg`}
                alt={labelFr(cls)}
                onError={() => setMissing((s) => new Set(s).add(cls))}
                className="w-full h-full object-cover group-hover:scale-105 transition-transform"
              />
              <span className="absolute bottom-0 inset-x-0 bg-black/55 text-white text-xs py-1">{labelFr(cls)}</span>
            </button>
          ))}
      </div>
      {classes.length > 0 && missing.size === classes.length && (
        <p className="text-sm text-slate-500 mt-2">
          Aucun exemple trouvé : lancez <code className="bg-slate-100 px-1 rounded">python scripts/make_samples.py</code>.
        </p>
      )}
      {classes.length === 0 && <p className="text-sm text-slate-500">Modèle non chargé : classes indisponibles.</p>}
    </div>
  )
}
