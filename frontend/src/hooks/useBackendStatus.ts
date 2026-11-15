import { useEffect, useState } from 'react'
import { api } from '../services/api'
import type { HealthResponse, ModelMetadata } from '../types'

/** Sonde /health toutes les 10 s et charge /model/metadata dès que le modèle est prêt. */
export function useBackendStatus(intervalMs = 10_000) {
  const [health, setHealth] = useState<HealthResponse | null>(null)
  const [metadata, setMetadata] = useState<ModelMetadata | null>(null)

  useEffect(() => {
    let cancelled = false
    let metaLoaded = false
    const poll = async () => {
      try {
        const h = await api.health()
        if (cancelled) return
        setHealth(h)
        if (h.model_loaded && !metaLoaded) {
          metaLoaded = true
          api
            .metadata()
            .then((m) => !cancelled && setMetadata(m))
            .catch(() => (metaLoaded = false))
        }
      } catch {
        if (!cancelled) setHealth(null)
      }
    }
    poll()
    const id = setInterval(poll, intervalMs)
    return () => {
      cancelled = true
      clearInterval(id)
    }
  }, [intervalMs])

  return { health, metadata }
}
