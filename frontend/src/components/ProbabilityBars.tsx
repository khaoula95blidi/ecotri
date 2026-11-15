import { labelFr, pct, type ClassProbability } from '../types'

export default function ProbabilityBars({ items }: { items: ClassProbability[] }) {
  return (
    <div>
      <h3 className="font-semibold text-slate-700 mb-2">Top {items.length} probabilités</h3>
      <ul className="space-y-2">
        {items.map((p, i) => (
          <li key={p.label}>
            <div className="flex justify-between text-sm mb-0.5">
              <span className={i === 0 ? 'font-semibold' : ''}>{labelFr(p.label)}</span>
              <span className="tabular-nums">{pct(p.probability)}</span>
            </div>
            <div className="h-2.5 rounded-full bg-slate-200 overflow-hidden">
              <div
                className={`h-full rounded-full bar-grow transition-all duration-700 ${i === 0 ? 'bg-eco-500' : 'bg-slate-400'}`}
                style={{ width: `${p.probability * 100}%` }}
              />
            </div>
          </li>
        ))}
      </ul>
    </div>
  )
}
