import axios from 'axios'

const REQUEST_TIMEOUT_MS = 90_000

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/+$/, '')

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: REQUEST_TIMEOUT_MS,
  headers: { Accept: 'application/json' },
})

export function toDataUri(mime, data) {
  if (typeof data !== 'string' || data.length === 0) return ''
  const safeMime = typeof mime === 'string' && /^image\/[a-z0-9.+-]+$/i.test(mime) ? mime : 'image/png'
  return `data:${safeMime};base64,${data}`
}

function detailFromResponse(data) {
  if (typeof data === 'string') return data.trim() || null
  if (!data || typeof data !== 'object') return null

  const detail = data.detail
  if (typeof detail === 'string') return detail.trim() || null

  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => (typeof item === 'string' ? item : item?.msg))
      .filter((item) => typeof item === 'string' && item.trim().length > 0)
    return messages.length > 0 ? messages.join(' · ') : null
  }

  if (detail && typeof detail === 'object' && typeof detail.msg === 'string') {
    return detail.msg.trim() || null
  }

  return null
}

export function toReadableError(error) {
  if (axios.isAxiosError(error)) {
    if (error.code === 'ERR_CANCELED') {
      return new Error('The request was cancelled.')
    }

    const detail = detailFromResponse(error.response?.data)
    if (detail) return new Error(detail)

    if (error.code === 'ECONNABORTED' || error.code === 'ETIMEDOUT') {
      return new Error(
        'The request timed out after 60 seconds. The model may still be warming up — try again in a moment.',
      )
    }

    if (!error.response) {
      return new Error('Could not reach the backend. Make sure the API is running and try again.')
    }

    return new Error(`The server returned HTTP ${error.response.status}. Check the backend logs for details.`)
  }

  if (error instanceof Error && error.message) return new Error(error.message)
  return new Error('Something went wrong while contacting the backend.')
}

async function getJson(path, options = {}) {
  try {
    const { data } = await client.get(path, { signal: options.signal })
    return data
  } catch (error) {
    throw toReadableError(error)
  }
}

export async function getHealth(options = {}) {
  return getJson('/health', options)
}

export async function getMetrics(options = {}) {
  return getJson('/metrics', options)
}

export async function getSamples(options = {}) {
  return getJson('/samples', options)
}

export async function analyzeImage(file, epsilon, options = {}) {
  if (!(file instanceof Blob)) {
    throw new Error('Choose an image before running the attack.')
  }

  const budget = Number(epsilon)
  if (!Number.isFinite(budget) || budget < 0 || budget > 0.1) {
    throw new Error('The perturbation budget must be between 0.000 and 0.100.')
  }

  const body = new FormData()
  body.append('file', file, file.name || 'image.png')
  body.append('epsilon', budget.toFixed(3))
  if (typeof options.trueLabel === 'string' && options.trueLabel.length > 0) {
    body.append('true_label', options.trueLabel)
  }

  try {
    const { data } = await client.post('/analyze', body, {
      signal: options.signal,
    })
    return data
  } catch (error) {
    throw toReadableError(error)
  }
}
