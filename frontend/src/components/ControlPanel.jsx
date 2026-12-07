const MIN_EPSILON = 0
const MAX_EPSILON = 0.1
const STEP = 0.005

/**
 * Translate an epsilon value into a short, plain-English label and caption.
 *
 * @param {number} value
 * @returns {{ label: string, tone: 'calm'|'warm'|'hot', text: string }}
 */
function describeEpsilon(value) {
  if (value <= 0) {
    return {
      label: 'Off',
      tone: 'calm',
      text: 'No perturbation is added, so this is a clean baseline run.',
    }
  }
  if (value <= 0.01) {
    return {
      label: 'Subtle',
      tone: 'calm',
      text: 'A barely-there shift in pixel values. Most people will not notice it.',
    }
  }
  if (value <= 0.02) {
    return {
      label: 'Mild',
      tone: 'calm',
      text: 'Light static. The image still reads normally, but the classifier is already being pushed.',
    }
  }
  if (value <= 0.045) {
    return {
      label: 'Balanced',
      tone: 'warm',
      text: 'Visible grain with a strong nudge — the classic FGSM working range.',
    }
  }
  if (value <= 0.07) {
    return {
      label: 'Obvious',
      tone: 'hot',
      text: 'Obvious noise. The attack budget is large and much easier to spot.',
    }
  }
  return {
    label: 'Heavy',
    tone: 'hot',
    text: 'Heavy static. The perturbation dominates the image and may push the attack past its useful range.',
  }
}

/**
 * Epsilon slider, live budget explainer and the run button.
 *
 * @param {Object} props
 * @param {number} props.epsilon - Current L-infinity budget.
 * @param {(epsilon: number) => void} props.onEpsilonChange - Updates the budget.
 * @param {() => void} props.onRun - Starts the FGSM analysis.
 * @param {boolean} props.loading - Whether an analysis is in flight.
 * @param {boolean} props.hasImage - Whether an image is selected.
 */
export default function ControlPanel({ epsilon, onEpsilonChange, onRun, loading, hasImage }) {
  const epsilonValue = Number.isFinite(epsilon) ? epsilon : 0
  const description = describeEpsilon(epsilonValue)
  const runDisabled = !hasImage || loading

  return (
    <section className="panel control-panel" aria-labelledby="control-title">
      <header className="panel__head">
        <h2 className="panel__title" id="control-title">
          Attack controls
        </h2>
      </header>

      <div className="epsilon-display">
        <div>
          <p className="epsilon-display__label">L∞ budget</p>
          <p className="epsilon-display__value">
            <span className="epsilon-display__symbol" aria-hidden="true">
              ε=
            </span>
            <span>{epsilonValue.toFixed(3)}</span>
          </p>
        </div>
        <span className={`epsilon-quality epsilon-quality--${description.tone}`}>{description.label}</span>
      </div>

      <label className="epsilon-slider-label" htmlFor="epsilon-budget">
        <span>Attack strength</span>
        <span className="epsilon-slider-label__range">0.000 – 0.100</span>
      </label>
      <input
        id="epsilon-budget"
        className="epsilon-slider"
        type="range"
        min={MIN_EPSILON}
        max={MAX_EPSILON}
        step={STEP}
        value={epsilonValue}
        onChange={(event) => onEpsilonChange(Number(event.target.value))}
        aria-valuetext={`${epsilonValue.toFixed(3)} — ${description.label}`}
        aria-describedby="epsilon-caption"
        disabled={loading}
      />

      <p className="epsilon-caption" id="epsilon-caption">
        <span>{description.text}</span>
      </p>

      <button
        type="button"
        className={`run-button${loading ? ' is-loading' : ''}`}
        onClick={onRun}
        disabled={runDisabled}
        aria-busy={loading}
        aria-describedby="run-hint"
      >
        {loading ? (
          <>
            <span className="spinner" aria-hidden="true" />
            <span>Running FGSM...</span>
          </>
        ) : (
          <>
            <svg
              width="16"
              height="16"
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth="1.8"
              strokeLinecap="round"
              strokeLinejoin="round"
              aria-hidden="true"
            >
              <path d="M13 2 4.5 13.5H11L10 22l8.5-11.5H12L13 2Z" />
            </svg>
            <span>Run attack</span>
          </>
        )}
      </button>
      <p className="run-hint" id="run-hint">
        {!hasImage
          ? 'Add or choose an image to unlock the attack.'
          : loading
            ? 'Running clean, adversarial, and hardened inference…'
            : null}
      </p>
    </section>
  )
}
