import { useState, type ChangeEvent, type DragEvent } from 'react'

interface Props {
  onFile: (file: File) => void
}

export default function Dropzone({ onFile }: Props) {
  const [dragging, setDragging] = useState(false)

  const onDrop = (e: DragEvent<HTMLLabelElement>) => {
    e.preventDefault()
    setDragging(false)
    const file = e.dataTransfer.files?.[0]
    if (file) onFile(file)
  }

  const onChange = (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    if (file) onFile(file)
    e.target.value = ''
  }

  return (
    <label
      htmlFor="file-input"
      onDragOver={(e) => {
        e.preventDefault()
        setDragging(true)
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      className={`flex flex-col items-center justify-center gap-3 h-64 rounded-2xl border-2 border-dashed cursor-pointer transition-colors ${
        dragging ? 'border-eco-500 bg-eco-50' : 'border-slate-300 bg-slate-50 hover:border-eco-500 hover:bg-eco-50/50'
      }`}
    >
      <svg className="w-12 h-12 text-eco-600" fill="none" viewBox="0 0 24 24" stroke="currentColor" strokeWidth={1.5}>
        <path
          strokeLinecap="round"
          strokeLinejoin="round"
          d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"
        />
      </svg>
      <p className="font-medium text-slate-700">Glissez-déposez une image ici</p>
      <p className="text-sm text-slate-500">ou cliquez pour parcourir · JPG, PNG, WEBP · 10 Mo max</p>
      <input id="file-input" type="file" accept="image/*" className="sr-only" onChange={onChange} />
    </label>
  )
}
