const MODEL_LABELS = {
  standard: 'Standard model',
  hardened: 'Hardened model',
  none: 'Noise map',
}

/**
 * Normalise a confidence (0..1 or 0..100) to a clamped percentage.
 *
 * @param {unknown} value
 * @returns {number|null}
 */
function toPercent(value) {
  if (value === null || value === undefined || value === '') return null
  const numeric = Number(value)
  if (!Number.isFinite(numeric)) return null
  const percent = numeric >= 0 && numeric <= 1 ? numeric * 100 : numeric
  return Math.min(100, Math.max(0, percent))
}

/**
 * @param {unknown} value
 * @returns {string}
 */
function formatPercent(value) {
  const percent = toPercent(value)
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
 * @param {Object|null} prediction
 * @returns {{ label: string, tone: 'success'|'danger'|'neutral' }|null}
 */
function scoreVerdict(prediction) {
  if (!prediction) return null
  if (prediction.correct === true) return { label: 'Correct', tone: 'success' }
  if (prediction.correct === false) return { label: 'Misclassified', tone: 'danger' }
  return { label: 'Unscored', tone: 'neutral' }
}

/**
 * One image panel in the comparison: image, model attribution, prediction,
 * confidence readout, correctness line and top-3 probabilities.
 *
 * @param {Object} props
 * @param {string} props.title - Panel title, e.g. "Original".
 * @param {'standard'|'hardened'|'none'} [props.model] - Which model produced the prediction.
 * @param {'default'|'wide'} [props.variant] - Default grid card or horizontal card.
 * @param {string} props.imageSrc - Data URI for the image.
 * @param {string} props.imageAlt - Accessible description of the image.
 * @param {Object|null} [props.prediction] - Prediction payload; omitted for the noise panel.
 * @param {string} [props.description] - One-line note for the perturbation panel.
 * @param {number} [props.epsilon] - L-infinity budget shown on the perturbation panel.
 */
export default function ResultCard({
  title,
  model = 'none',
  variant = 'default',
  imageSrc,
  imageAlt,
  prediction = null,
  description,
  epsilon,
}) {
  const modelLabel = MODEL_LABELS[model] ?? MODEL_LABELS.none
  const verdict = scoreVerdict(prediction)
  const topK = Array.isArray(prediction?.top_k) ? prediction.top_k.slice(0, 3) : []

  return (
    <article className={`result-card${variant === 'wide' ? ' result-card--wide' : ''}`}>
      <header className="result-card__head">
        <h3 className="result-card__title">{title}</h3>
        <p className={`result-card__model result-card__model--${model}`}>{modelLabel}</p>
      </header>

      <div className="result-card__media">
        {imageSrc ? (
          <img src={imageSrc} alt={imageAlt} />
        ) : (
          <span className="result-card__media-empty">Image unavailable</span>
        )}
      </div>

      <div className="result-card__body">
        {prediction ? (
          <>
            <div className="prediction">
              <div className="prediction__top">
                <div className="prediction__primary">
                  <p className="prediction__label">Predicted class</p>
                  <p className="prediction__class" title={prediction.label}>
                    {prediction.label ?? 'Unknown class'}
                  </p>
                </div>
                {verdict ? (
                  <span className={`card-verdict card-verdict--${verdict.tone}`}>{verdict.label}</span>
                ) : null}
              </div>

              <p className="confidence">
                <span>Confidence</span>
                <span className="confidence__value">{formatPercent(prediction.confidence)}</span>
              </p>
            </div>

            {topK.length > 0 ? (
              <div className="topk">
                <p className="topk__title">Top 3 probabilities</p>
                <ul className="topk__list" aria-label="Top 3 predicted classes">
                  {topK.map((entry, position) => (
                    <li className="topk__row" key={`${entry.label}-${position}`}>
                      <span className="topk__name" title={entry.label}>
                        {entry.label}
                      </span>
                      <span className="topk__pct">{formatPercent(entry.confidence)}</span>
                    </li>
                  ))}
                </ul>
              </div>
            ) : null}
          </>
        ) : model === 'none' ? (
          <div className="noise-note">
            <p className="noise-note__text">{description ?? 'Noise amplified 10×'}</p>
            <p className="noise-note__meta">
              <span>L∞ budget</span>
              <span className="noise-note__value">ε = {formatEpsilon(epsilon)}</span>
            </p>
          </div>
        ) : (
          <p className="result-note__text">
            The backend did not return a prediction for this panel. Run the analysis again.
          </p>
        )}
      </div>
    </article>
  )
}
