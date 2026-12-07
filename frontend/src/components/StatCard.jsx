/**
 * Inline icon set used by the benchmark strip.
 *
 * @param {{ name: 'dataset'|'clean'|'attack'|'target'|'shield' }} props
 */
function StatIcon({ name }) {
  return (
    <svg
      width="15"
      height="15"
      viewBox="0 0 20 20"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.5"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      {name === 'dataset' ? (
        <>
          <rect x="3" y="3.5" width="14" height="13" rx="2" />
          <path d="M3 8h14M8 8v8.5" />
        </>
      ) : null}
      {name === 'clean' ? (
        <>
          <circle cx="10" cy="10" r="6.5" />
          <path d="m6.8 10.2 2.1 2.1 4.3-4.6" />
        </>
      ) : null}
      {name === 'attack' ? (
        <>
          <path d="M10 2.5v15M2.5 10h15" />
          <circle cx="10" cy="10" r="3.3" />
        </>
      ) : null}
      {name === 'target' ? (
        <>
          <circle cx="10" cy="10" r="6.5" />
          <circle cx="10" cy="10" r="2.4" />
          <path d="M10 1.5v2.5M10 16v2.5M1.5 10H4M16 10h2.5" />
        </>
      ) : null}
      {name === 'shield' ? (
        <>
          <path d="M10 2.5 16 5v4.5c0 3.8-2.4 6.3-6 8-3.6-1.7-6-4.2-6-8V5l6-2.5Z" />
          <path d="m7.3 9.7 1.8 1.8 3.6-4" />
        </>
      ) : null}
    </svg>
  )
}

/**
 * A compact benchmark metric card for the stats strip.
 *
 * @param {Object} props
 * @param {string} props.label - Metric name.
 * @param {string} props.value - Preformatted metric value.
 * @param {string} props.hint - Short supporting description.
 * @param {'neutral'|'good'|'danger'|'accent'} [props.tone] - Accent colour role.
 * @param {'dataset'|'clean'|'attack'|'target'|'shield'} [props.icon] - Icon key.
 */
export default function StatCard({ label, value, hint, tone = 'neutral', icon = 'dataset' }) {
  return (
    <div className={`stat-card stat-card--${tone}`}>
      <div className="stat-card__top">
        <span className="stat-card__icon">
          <StatIcon name={icon} />
        </span>
        <span className="stat-card__label">{label}</span>
      </div>
      <p className="stat-card__value">{value}</p>
      <p className="stat-card__hint">{hint}</p>
    </div>
  )
}
