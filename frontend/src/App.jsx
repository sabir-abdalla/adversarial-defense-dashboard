import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import ControlPanel from './components/ControlPanel.jsx'
import ImageComparison from './components/ImageComparison.jsx'
import ImageUploader from './components/ImageUploader.jsx'
import StatCard from './components/StatCard.jsx'
import { analyzeImage, getHealth, getMetrics, getSamples, toDataUri } from './services/api.js'

const HEALTH_LABELS = {
  checking: 'Checking backend',
  online: 'Backend online',
  offline: 'Backend offline',
}

/**
 * @param {unknown} value
 * @returns {number|null}
 */
function toPercentPoints(value) {
  if (value === null || value === undefined || value === '') return null
  const numeric = Number(value)
  if (!Number.isFinite(numeric)) return null
  return numeric >= 0 && numeric <= 1 ? numeric * 100 : numeric
}

/**
 * @param {unknown} value
 * @returns {string}
 */
function formatPercent(value) {
  const percent = toPercentPoints(value)
  return percent === null ? '—' : `${percent.toFixed(1)}%`
}

/**
 * @param {unknown} value
 * @returns {string}
 */
function formatEpsilon(value) {
  if (value === null || value === undefined || value === '') return '—'
  const numeric = Number(value)
  return Number.isFinite(numeric) ? numeric.toFixed(3) : '—'
}

/**
 * Convert an API sample into a File so it can travel through the same
 * multipart analysis path as a user upload.
 *
 * @param {{label: string, mime: string, data: string}} sample
 * @returns {Promise<File>}
 */
async function sampleToFile(sample) {
  const response = await fetch(toDataUri(sample.mime, sample.data))
  const blob = await response.blob()
  const extension = sample.mime === 'image/jpeg' ? 'jpg' : sample.mime === 'image/webp' ? 'webp' : 'png'
  const baseName =
    String(sample.label ?? 'sample')
      .trim()
      .toLowerCase()
      .replace(/[^a-z0-9]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'sample'
  return new File([blob], `${baseName}.${extension}`, { type: sample.mime || 'image/png' })
}

/**
 * Live backend status line — plain text with a dot, no pill.
 *
 * @param {{ status: 'checking'|'online'|'offline', device?: string }} props
 */
function BackendStatus({ status, device }) {
  const label = HEALTH_LABELS[status] ?? HEALTH_LABELS.checking
  const title =
    status === 'online'
      ? `API reachable${device ? ` on ${device.toUpperCase()}` : ''}`
      : status === 'offline'
        ? 'The API health check failed. Start the backend to run analyses.'
        : 'Contacting the API…'

  return (
    <span className={`status status--${status}`} role="status" aria-live="polite" title={title}>
      <span className="status__dot" aria-hidden="true" />
      <span>{label}</span>
      {status === 'online' && device ? <span className="status__device">{device}</span> : null}
    </span>
  )
}

/**
 * Headline verdict and factual readout for a completed analysis.
 *
 * @param {{ result: Object }} props
 */
function VerdictBanner({ result }) {
  const verdict = result?.verdict ?? {}
  const predictions = result?.predictions ?? {}
  const attackSucceeded = Boolean(verdict.attack_succeeded)
  const defenseRecovered = Boolean(verdict.defense_recovered)
  const epsilon = Number(result?.epsilon ?? verdict.epsilon)
  const trueLabel = verdict.true_label
  const cleanLabel = predictions.clean?.label
  const adversarialLabel = predictions.adversarial?.label
  const hardenedLabel = predictions.hardened?.label

  const tone = attackSucceeded ? (defenseRecovered ? 'warning' : 'danger') : 'safe'

  let headline
  let description
  if (attackSucceeded && defenseRecovered) {
    headline = 'Attack landed — defense recovered'
    description = `The standard model flipped to “${adversarialLabel ?? 'another class'}” at ε = ${formatEpsilon(
      epsilon,
    )}; the hardened model kept the correct class.`
  } else if (attackSucceeded) {
    headline = 'Attack succeeded — both models fooled'
    description = `A budget of ε = ${formatEpsilon(
      epsilon,
    )} pushed the standard model to “${adversarialLabel ?? 'another class'}”, and the hardened model missed too.`
  } else {
    headline = 'Attack failed — standard model held'
    description = `The standard model kept its prediction${
      cleanLabel ? ` of “${cleanLabel}”` : ''
    } under the full ε = ${formatEpsilon(epsilon)} budget.`
  }

  return (
    <section className={`verdict verdict--${tone}`} aria-labelledby="verdict-headline">
      <span className="verdict__icon" aria-hidden="true">
        <svg
          width="22"
          height="22"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          {tone === 'safe' ? (
            <>
              <path d="M12 3 20 6.2v5.5c0 4.8-3 8-8 10-5-2-8-5.2-8-10V6.2L12 3Z" />
              <path d="m8.5 11.8 2.4 2.4 4.8-5.2" />
            </>
          ) : (
            <>
              <path d="M12 3.5 21 20H3L12 3.5Z" />
              <path d="M12 9v5M12 17.2h.01" />
            </>
          )}
        </svg>
      </span>

      <div className="verdict__body">
        <h2 className="verdict__headline" id="verdict-headline">
          {headline}
        </h2>
        <p className="verdict__copy">{description}</p>
        <div className="verdict__status">
          <span className={`verdict__status-item verdict__status-item--${attackSucceeded ? 'danger' : 'success'}`}>
            <span className="verdict__dot" aria-hidden="true" />
            Attack {attackSucceeded ? 'succeeded' : 'failed'}
          </span>
          <span className={`verdict__status-item verdict__status-item--${defenseRecovered ? 'success' : 'danger'}`}>
            <span className="verdict__dot" aria-hidden="true" />
            Defense {defenseRecovered ? 'recovered' : 'did not recover'}
          </span>
        </div>
      </div>

      <dl className="verdict__facts">
        <div className="verdict__fact">
          <dt>True label</dt>
          <dd>{trueLabel ?? '—'}</dd>
        </div>
        <div className="verdict__fact">
          <dt>Standard: clean → attacked</dt>
          <dd className="verdict__shift">
            <span>{cleanLabel ?? '—'}</span>
            <span className="verdict__shift-arrow" aria-hidden="true">
              →
            </span>
            <span>{adversarialLabel ?? '—'}</span>
          </dd>
        </div>
        <div className="verdict__fact">
          <dt>Hardened prediction</dt>
          <dd>{hardenedLabel ?? '—'}</dd>
        </div>
      </dl>
    </section>
  )
}

/**
 * First-run explanation shown before any analysis exists.
 *
 * @param {Object} props
 * @param {() => void} props.onBrowse - Opens the uploader's hidden file input.
 * @param {() => void} props.onPickSample - Loads the first available sample.
 * @param {boolean} props.canPickSample - Whether a sample can be loaded right now.
 */
function EmptyState({ onBrowse, onPickSample, canPickSample }) {
  return (
    <div className="empty-state">
      <div className="empty-state__content">
        <svg
          className="empty-state__icon"
          width="36"
          height="36"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.4"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <path d="M12 3 20 6.2v5.5c0 4.8-3 8-8 10-5-2-8-5.2-8-10V6.2L12 3Z" />
          <path d="M8.2 12.2h2.1l1.2-2.7 1.7 5 1.2-2.3h2" />
        </svg>
        <h2 className="empty-state__title">Ready to fool a classifier?</h2>
        <p className="empty-state__copy">
          Pick an image, set the noise budget, and run FGSM to compare the clean, attacked, and defended predictions.
        </p>
        <div className="empty-state__actions">
          <button type="button" className="button-primary empty-state__cta" onClick={onBrowse}>
            Choose an image
          </button>
          <button
            type="button"
            className="empty-state__sample-btn"
            onClick={onPickSample}
            disabled={!canPickSample}
          >
            or try a sample image
          </button>
        </div>
      </div>
    </div>
  )
}

/**
 * Loading skeleton that mirrors the final comparison layout.
 */
function ResultsSkeleton() {
  return (
    <div className="results-skeleton" aria-hidden="true">
      <div className="skeleton skeleton--verdict" />
      <div className="skeleton-grid">
        {[0, 1, 2].map((index) => (
          <div className="skeleton-card" key={index}>
            <div className="skeleton skeleton-card__media" />
            <div className="skeleton skeleton-card__line skeleton-card__line--wide" />
            <div className="skeleton skeleton-card__line" />
            <div className="skeleton skeleton-card__line skeleton-card__line--short" />
            <div className="skeleton skeleton-card__line skeleton-card__line--short" />
          </div>
        ))}
      </div>
      <div className="skeleton skeleton--wide-bar" />
    </div>
  )
}

/**
 * Readable failure state with the backend's detail and a retry action.
 *
 * @param {{ message: string, onRetry: () => void, canRetry: boolean }} props
 */
function ErrorState({ message, onRetry, canRetry }) {
  return (
    <div className="error-state" role="alert">
      <span className="error-state__icon" aria-hidden="true">
        <svg
          width="24"
          height="24"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="1.7"
          strokeLinecap="round"
          strokeLinejoin="round"
        >
          <circle cx="12" cy="12" r="9" />
          <path d="M12 7.5v5.5M12 16.8h.01" />
        </svg>
      </span>
      <h2 className="error-state__title">The run didn’t complete</h2>
      <p className="error-state__copy">
        The backend returned an error. Fix the issue, then retry without losing your image or budget.
      </p>
      <p className="error-state__detail">{message}</p>
      <div className="error-state__actions">
        <button type="button" className="button-primary" onClick={onRetry} disabled={!canRetry}>
          Retry run
        </button>
        {!canRetry ? <span className="error-state__hint">Choose an image to re-enable retry.</span> : null}
      </div>
    </div>
  )
}

/**
 * Completed analysis: verdict plus image comparison.
 *
 * @param {{ result: Object }} props
 */
function AnalysisResult({ result }) {
  return (
    <>
      <VerdictBanner result={result} />
      <ImageComparison
        images={result.images}
        predictions={result.predictions}
        epsilon={result.epsilon}
      />
    </>
  )
}

/**
 * Adversarial Defense Lab application shell.
 */
export default function App() {
  const [health, setHealth] = useState(null)
  const [healthChecked, setHealthChecked] = useState(false)
  const [samples, setSamples] = useState([])
  const [samplesLoading, setSamplesLoading] = useState(true)
  const [metrics, setMetrics] = useState(null)
  const [selectedFile, setSelectedFile] = useState(null)
  const [selectedSampleId, setSelectedSampleId] = useState(null)
  const [selectedSampleLabel, setSelectedSampleLabel] = useState(null)
  const [epsilon, setEpsilon] = useState(0.03)
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)

  const abortControllerRef = useRef(null)
  const sampleTokenRef = useRef(0)
  /* Registration slot for the uploader's hidden file-input opener. */
  const pickerRef = useRef(null)

  useEffect(() => {
    let active = true
    let inFlight = null

    const checkHealth = async () => {
      inFlight?.abort()
      const controller = new AbortController()
      inFlight = controller
      try {
        const data = await getHealth({ signal: controller.signal })
        if (!active) return
        setHealth(data)
        setHealthChecked(true)
      } catch {
        if (!active || controller.signal.aborted) return
        setHealth(null)
        setHealthChecked(true)
      }
    }

    void checkHealth()
    const timer = window.setInterval(checkHealth, 30_000)

    return () => {
      active = false
      window.clearInterval(timer)
      inFlight?.abort()
    }
  }, [])

  useEffect(() => {
    let active = true
    const controller = new AbortController()

    getSamples({ signal: controller.signal })
      .then((data) => {
        if (active) setSamples(Array.isArray(data?.samples) ? data.samples : [])
      })
      .catch(() => {
        if (active) setSamples([])
      })
      .finally(() => {
        if (active) setSamplesLoading(false)
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [])

  useEffect(() => {
    let active = true
    const controller = new AbortController()

    getMetrics({ signal: controller.signal })
      .then((data) => {
        if (active) setMetrics(data)
      })
      .catch(() => {
        if (active) setMetrics(null)
      })

    return () => {
      active = false
      controller.abort()
    }
  }, [])

  useEffect(
    () => () => {
      abortControllerRef.current?.abort()
      sampleTokenRef.current += 1
    },
    [],
  )

  const handleFileSelected = useCallback((file) => {
    sampleTokenRef.current += 1
    setSelectedFile(file)
    setSelectedSampleId(null)
    setSelectedSampleLabel(null)
    setResult(null)
    setError(null)
  }, [])

  const handleRemoveFile = useCallback(() => {
    sampleTokenRef.current += 1
    setSelectedFile(null)
    setSelectedSampleId(null)
    setSelectedSampleLabel(null)
    setResult(null)
    setError(null)
  }, [])

  const handleSelectSample = useCallback(async (sample) => {
    const token = ++sampleTokenRef.current
    setError(null)
    try {
      const file = await sampleToFile(sample)
      if (token !== sampleTokenRef.current) return
      setSelectedFile(file)
      setSelectedSampleId(sample.id)
      setSelectedSampleLabel(typeof sample.label === 'string' ? sample.label : null)
      setResult(null)
    } catch {
      if (token === sampleTokenRef.current) {
        setError('That sample could not be loaded. Pick another one or upload your own image.')
      }
    }
  }, [])

  const handleEpsilonChange = useCallback((nextEpsilon) => {
    const numeric = Number(nextEpsilon)
    if (!Number.isFinite(numeric)) return
    setEpsilon(Math.min(0.1, Math.max(0, numeric)))
  }, [])

  /**
   * ImageUploader hands back its file-picker opener so the empty state can
   * trigger the exact same hidden input.
   *
   * @param {Function|null} openFilePicker
   */
  const handlePickerReady = useCallback((openFilePicker) => {
    pickerRef.current = typeof openFilePicker === 'function' ? openFilePicker : null
  }, [])

  const handleBrowse = useCallback(() => {
    pickerRef.current?.()
  }, [])

  const handlePickSample = useCallback(() => {
    const [firstSample] = samples
    if (firstSample) void handleSelectSample(firstSample)
  }, [samples, handleSelectSample])

  const runAnalysis = useCallback(async () => {
    if (!selectedFile || loading) return

    abortControllerRef.current?.abort()
    const controller = new AbortController()
    abortControllerRef.current = controller

    setLoading(true)
    setError(null)
    setResult(null)

    try {
      const data = await analyzeImage(selectedFile, epsilon, {
        signal: controller.signal,
        trueLabel: selectedSampleLabel ?? undefined,
      })
      if (!controller.signal.aborted) setResult(data)
    } catch (caughtError) {
      if (!controller.signal.aborted) {
        setError(caughtError instanceof Error ? caughtError.message : 'The analysis failed. Please try again.')
      }
    } finally {
      if (!controller.signal.aborted) setLoading(false)
      if (abortControllerRef.current === controller) abortControllerRef.current = null
    }
  }, [selectedFile, selectedSampleLabel, epsilon, loading])

  const healthStatus = health?.status === 'ok' ? 'online' : healthChecked ? 'offline' : 'checking'

  const stats = useMemo(() => {
    if (!metrics?.base || !metrics?.hardened) return null

    const standardAttack = toPercentPoints(metrics.base.adversarial_accuracy)
    const hardenedAttack = toPercentPoints(metrics.hardened.adversarial_accuracy)
    const lift = standardAttack !== null && hardenedAttack !== null ? hardenedAttack - standardAttack : null
    const classCount = Array.isArray(metrics.classes) ? metrics.classes.length : null
    const metricsEpsilon = Number(metrics.epsilon)

    return [
      {
        key: 'dataset',
        icon: 'dataset',
        label: 'Benchmark',
        value: metrics.dataset || 'CIFAR-10',
        hint: classCount ? `${classCount} image classes` : 'Image classification',
        tone: 'neutral',
      },
      {
        key: 'clean',
        icon: 'clean',
        label: 'Standard, clean',
        value: formatPercent(metrics.base.clean_accuracy),
        hint: 'Accuracy with no attack',
        tone: 'good',
      },
      {
        key: 'attacked',
        icon: 'attack',
        label: 'Standard, attacked',
        value: formatPercent(metrics.base.adversarial_accuracy),
        hint: Number.isFinite(metricsEpsilon) ? `Accuracy at ε = ${formatEpsilon(metricsEpsilon)}` : 'Accuracy under attack',
        tone: 'danger',
      },
      {
        key: 'attack-success',
        icon: 'target',
        label: 'Attack success',
        value: formatPercent(metrics.base.attack_success_rate),
        hint: 'Images the attack flipped',
        tone: 'danger',
      },
      {
        key: 'hardened',
        icon: 'shield',
        label: 'Hardened, attacked',
        value: formatPercent(metrics.hardened.adversarial_accuracy),
        hint: lift !== null ? `${lift >= 0 ? '+' : ''}${lift.toFixed(1)} pts vs standard` : 'Accuracy under attack',
        tone: 'accent',
      },
    ]
  }, [metrics])

  const liveMessage = loading
    ? 'Running FGSM attack. Waiting for predictions.'
    : result
      ? `Analysis complete. Attack ${
          result.verdict?.attack_succeeded ? 'succeeded' : 'failed'
        }. Defense ${result.verdict?.defense_recovered ? 'recovered' : 'did not recover'}.`
      : ''

  return (
    <>
      <a className="skip-link" href="#analysis">
        Skip to analysis
      </a>

      <div className="app-shell">
        <p className="visually-hidden" aria-live="polite">
          {liveMessage}
        </p>

        <header className="app-header">
          <div className="brand">
            <h1>Adversarial Defense Lab</h1>
            <p className="brand__subtitle">
              Run an FGSM attack on a CIFAR-10 classifier, then see adversarial training defend it.
            </p>
          </div>

          <div className="header__aside">
            <BackendStatus status={healthStatus} device={health?.device} />
          </div>
        </header>

        <main className="app-main" id="analysis" tabIndex={-1}>
          {stats ? (
            <section className="stats-strip" aria-label="Model benchmark snapshot">
              {stats.map((stat) => (
                <StatCard
                  key={stat.key}
                  label={stat.label}
                  value={stat.value}
                  hint={stat.hint}
                  tone={stat.tone}
                  icon={stat.icon}
                />
              ))}
            </section>
          ) : null}

          <div className="workbench">
            <aside className="sidebar" aria-label="Attack setup">
              <ImageUploader
                file={selectedFile}
                onFileSelected={handleFileSelected}
                onRemove={handleRemoveFile}
                samples={samples}
                samplesLoading={samplesLoading}
                onSelectSample={handleSelectSample}
                selectedSampleId={selectedSampleId}
                disabled={loading}
                onPickerReady={handlePickerReady}
              />
              <ControlPanel
                epsilon={epsilon}
                onEpsilonChange={handleEpsilonChange}
                onRun={runAnalysis}
                loading={loading}
                hasImage={Boolean(selectedFile)}
              />
            </aside>

            <section className="results-column" aria-label="Analysis results" aria-busy={loading}>
              {error ? (
                <ErrorState
                  message={error}
                  onRetry={runAnalysis}
                  canRetry={Boolean(selectedFile) && !loading}
                />
              ) : loading ? (
                <ResultsSkeleton />
              ) : result ? (
                <AnalysisResult result={result} />
              ) : (
                <EmptyState
                  onBrowse={handleBrowse}
                  onPickSample={handlePickSample}
                  canPickSample={!samplesLoading && samples.length > 0}
                />
              )}
            </section>
          </div>
        </main>

        <footer className="app-footer">
          <span>FGSM teaching demo</span>
        </footer>
      </div>
    </>
  )
}
