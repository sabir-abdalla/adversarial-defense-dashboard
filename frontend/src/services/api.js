import axios from 'axios'

// A cold start on a free host can take most of a minute, so allow headroom.
const REQUEST_TIMEOUT_MS = 90_000

// `/api` works behind the Vite/nginx proxy. A static host (GitHub Pages) has no
// proxy, so the deployed build points at the API's absolute URL instead.
const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/+$/, '')

const client = axios.create({
  baseURL: API_BASE_URL,
  timeout: REQUEST_TIMEOUT_MS,
  headers: { Accept: 'application/json' },
})

/**
 * Convert a raw base64 payload returned by the API into a data URI.
 *
 * @param {string} mime - The image MIME type, e.g. "image/png".
 * @param {string} data - Raw base64 data without a data URI prefix.
 * @returns {string} A data URI, or an empty string when data is missing.
 */
export function toDataUri(mime, data) {
  if (typeof data !== 'string' || data.length === 0) return ''
  const safeMime = typeof mime === 'string' && /^image\/[a-z0-9.+-]+$/i.test(mime) ? mime : 'image/png'
  return `data:${safeMime};base64,${data}`
}

/**
 * Pull a human-readable message out of a FastAPI error body.
 *
 * @param {unknown} data
 * @returns {string|null}
 */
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

/**
 * Translate an axios failure into a readable Error, preferring the server's
 * `detail` string and falling back to network or timeout guidance.
 *
 * @param {unknown} error
 * @returns {Error}
 */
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

/**
 * Fetch backend health, device and class metadata.
 *
 * @param {{ signal?: AbortSignal }} [options]
 * @returns {Promise<{status: string, device: string, classes: string[], models: object}>}
 */
export async function getHealth(options = {}) {
  return getJson('/health', options)
}

/**
 * Fetch the benchmark snapshot for the standard and hardened models.
 *
 * @param {{ signal?: AbortSignal }} [options]
 * @returns {Promise<object>}
 */
export async function getMetrics(options = {}) {
  return getJson('/metrics', options)
}

/**
 * Fetch the built-in CIFAR-10 sample images.
 *
 * @param {{ signal?: AbortSignal }} [options]
 * @returns {Promise<{samples: Array<{id: string, label: string, mime: string, data: string}>}>}
 */
export async function getSamples(options = {}) {
  return getJson('/samples', options)
}

/**
 * Submit an image and an L-infinity budget for a full FGSM analysis.
 *
 * @param {File|Blob} file - The image to attack.
 * @param {number} epsilon - L-infinity budget between 0 and 0.1.
 * @param {{ signal?: AbortSignal, trueLabel?: string }} [options] - `trueLabel`
 *   is sent for built-in samples, where the ground-truth class is known; it
 *   lets the backend mark predictions as correct or misclassified.
 * @returns {Promise<object>} The frozen /api/analyze response.
 */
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
