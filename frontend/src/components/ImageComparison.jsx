import ResultCard from './ResultCard.jsx'
import { toDataUri } from '../services/api.js'

/**
 * Three-panel visual comparison plus the hardened model's verdict on the
 * same adversarial image.
 *
 * @param {Object} props
 * @param {Object} props.images - { original, adversarial, perturbation } base64 payloads.
 * @param {Object} props.predictions - { clean, adversarial, hardened } predictions.
 * @param {number} props.epsilon - L-infinity budget used for this analysis.
 */
export default function ImageComparison({ images, predictions, epsilon }) {
  const originalSrc = toDataUri(images?.original?.mime, images?.original?.data)
  const adversarialSrc = toDataUri(images?.adversarial?.mime, images?.adversarial?.data)
  const perturbationSrc = toDataUri(images?.perturbation?.mime, images?.perturbation?.data)

  const clean = predictions?.clean
  const adversarial = predictions?.adversarial
  const hardened = predictions?.hardened

  return (
    <section className="comparison" aria-labelledby="comparison-title">
      <header className="comparison__heading">
        <h2 className="comparison__title" id="comparison-title">
          Three views of the same attack
        </h2>
        <p className="comparison__subtitle">Clean → attacked → amplified noise</p>
      </header>

      <div className="comparison__grid">
        <ResultCard
          title="Original"
          model="standard"
          imageSrc={originalSrc}
          imageAlt={`Clean input image; the standard model predicted ${clean?.label ?? 'no class'}.`}
          prediction={clean}
        />

        <ResultCard
          title="Adversarial"
          model="standard"
          imageSrc={adversarialSrc}
          imageAlt={`Adversarially perturbed image; the standard model predicted ${adversarial?.label ?? 'no class'}.`}
          prediction={adversarial}
        />

        <ResultCard
          title="Perturbation"
          model="none"
          imageSrc={perturbationSrc}
          imageAlt="Visualization of the FGSM perturbation with noise amplified 10x."
          description="Noise amplified 10×"
          epsilon={epsilon}
        />
      </div>

      <ResultCard
        variant="wide"
        title="Defended evaluation"
        model="hardened"
        imageSrc={adversarialSrc}
        imageAlt={`The adversarial image evaluated by the hardened model; predicted ${hardened?.label ?? 'no class'}.`}
        prediction={hardened}
      />
    </section>
  )
}
