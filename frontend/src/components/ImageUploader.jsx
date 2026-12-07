import { useCallback, useEffect, useRef, useState } from 'react'
import { toDataUri } from '../services/api.js'

const MAX_FILE_BYTES = 8 * 1024 * 1024
const ACCEPTED_TYPES = ['image/png', 'image/jpeg', 'image/webp']
const SAMPLE_COUNT = 6

/**
 * @param {number} bytes
 * @returns {string}
 */
function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 KB'
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

/**
 * Drag-and-drop uploader with validation, a preview, and a strip of API samples.
 *
 * @param {Object} props
 * @param {File|null} props.file - The currently selected image.
 * @param {(file: File) => void} props.onFileSelected - Called after a valid file is chosen.
 * @param {() => void} props.onRemove - Clears the current image.
 * @param {Array<{id: string, label: string, mime: string, data: string}>} props.samples - API samples.
 * @param {boolean} props.samplesLoading - Whether samples are still loading.
 * @param {(sample: Object) => Promise<void>|void} props.onSelectSample - Picks a sample image.
 * @param {string|null} props.selectedSampleId - Highlights the active sample.
 * @param {boolean} [props.disabled] - Locks input while an analysis is running.
 * @param {Function} [props.onPickerReady] - Receives the hidden input's opener, or null on unmount.
 */
export default function ImageUploader({
  file,
  onFileSelected,
  onRemove,
  samples,
  samplesLoading,
  onSelectSample,
  selectedSampleId,
  disabled = false,
  onPickerReady,
}) {
  const inputRef = useRef(null)
  const validationToken = useRef(0)
  const [previewUrl, setPreviewUrl] = useState(null)
  const [dragActive, setDragActive] = useState(false)
  const [uploadError, setUploadError] = useState(null)
  const [validating, setValidating] = useState(false)

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null)
      return undefined
    }
    const objectUrl = URL.createObjectURL(file)
    setPreviewUrl(objectUrl)
    return () => URL.revokeObjectURL(objectUrl)
  }, [file])

  useEffect(
    () => () => {
      validationToken.current += 1
    },
    [],
  )

  /* Open the hidden file input; blocked while an analysis is running. */
  const openFilePicker = useCallback(() => {
    if (disabled || validating) return
    inputRef.current?.click()
  }, [disabled, validating])

  /* Hand the file-picker opener to the app so the empty state can reuse it. */
  useEffect(() => {
    onPickerReady?.(openFilePicker)
    return () => onPickerReady?.(null)
  }, [onPickerReady, openFilePicker])

  /**
   * Validate MIME type, size and decodability before handing a file to the app.
   *
   * @param {File} candidate
   */
  async function validateAndSelect(candidate) {
    if (!candidate || disabled) return

    const token = ++validationToken.current
    setUploadError(null)
    setValidating(false)

    if (!ACCEPTED_TYPES.includes(candidate.type)) {
      setUploadError('Unsupported file type. Use a PNG, JPG, or WebP image.')
      return
    }
    if (candidate.size === 0) {
      setUploadError('That file is empty. Choose a different image.')
      return
    }
    if (candidate.size > MAX_FILE_BYTES) {
      setUploadError('That image is larger than 8 MB. Choose a smaller file.')
      return
    }

    setValidating(true)
    try {
      if (typeof createImageBitmap === 'function') {
        const bitmap = await createImageBitmap(candidate)
        bitmap.close?.()
      }
    } catch {
      if (token === validationToken.current) {
        setUploadError('That file could not be decoded as an image. Try a different PNG, JPG, or WebP.')
      }
      return
    } finally {
      if (token === validationToken.current) setValidating(false)
    }

    if (token !== validationToken.current) return
    onFileSelected(candidate)
  }

  function handleInputChange(event) {
    const [candidate] = event.target.files ?? []
    event.target.value = ''
    if (candidate) void validateAndSelect(candidate)
  }

  function handleDrop(event) {
    event.preventDefault()
    setDragActive(false)
    if (disabled || validating) return
    const [candidate] = event.dataTransfer.files ?? []
    if (candidate) void validateAndSelect(candidate)
  }

  function handleDragOver(event) {
    event.preventDefault()
    if (!disabled && !validating) {
      event.dataTransfer.dropEffect = 'copy'
      setDragActive(true)
    }
  }

  function handleDragLeave(event) {
    const nextTarget = event.relatedTarget
    if (!(nextTarget instanceof Node) || !event.currentTarget.contains(nextTarget)) {
      setDragActive(false)
    }
  }

  function handleRemoveClick() {
    setUploadError(null)
    setDragActive(false)
    onRemove()
  }

  function handleSampleClick(sample) {
    setUploadError(null)
    void onSelectSample(sample)
  }

  const interactionDisabled = disabled || validating
  const uploadStatus = disabled ? 'Locked while running' : validating ? 'Checking image…' : 'Ready for analysis'

  return (
    <section className="panel uploader-panel" aria-labelledby="uploader-title">
      <header className="panel__head">
        <h2 className="panel__title" id="uploader-title">
          Input image
        </h2>
      </header>

      <label htmlFor="image-upload-input" className="visually-hidden">
        Choose an image to attack
      </label>
      <input
        ref={inputRef}
        id="image-upload-input"
        className="visually-hidden"
        type="file"
        accept={ACCEPTED_TYPES.join(',')}
        onChange={handleInputChange}
        disabled={interactionDisabled}
        tabIndex={-1}
      />
      <span id="upload-hint" className="visually-hidden">
        PNG, JPG or WebP images up to 8 MB. Drag and drop a file or click to browse.
      </span>

      <button
        type="button"
        className={`dropzone${dragActive ? ' dropzone--active' : ''}`}
        onClick={openFilePicker}
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        disabled={interactionDisabled}
        aria-label={
          file ? `Replace the selected image, ${file.name}` : 'Upload an image: click to browse or drop a file'
        }
        aria-describedby="upload-hint"
        aria-busy={validating}
      >
        {file ? (
          <span className="upload-preview">
            {previewUrl ? (
              <img
                className="upload-preview__thumb"
                src={previewUrl}
                alt={`Preview of ${file.name}`}
              />
            ) : (
              <span className="upload-preview__thumb upload-preview__thumb--empty" aria-hidden="true" />
            )}
            <span className="upload-preview__meta">
              <span className="upload-preview__name" title={file.name}>
                {file.name}
              </span>
              <span className="upload-preview__detail">
                {formatBytes(file.size)}
              </span>
            </span>
            <span className="upload-preview__action" aria-hidden="true">
              Replace image
            </span>
          </span>
        ) : (
          <>
            <span className="dropzone__icon">
              <svg
                width="21"
                height="21"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.6"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5" />
                <path d="M4 15.5v2A2.5 2.5 0 0 0 6.5 20h11a2.5 2.5 0 0 0 2.5-2.5v-2" />
              </svg>
            </span>
            <span className="dropzone__title">{validating ? 'Checking image…' : 'Drop an image here'}</span>
            <span className="dropzone__hint">PNG, JPG or WebP, up to 8 MB</span>
          </>
        )}
      </button>

      {file ? (
        <div className="upload-actions">
          <span className="upload-actions__status">
            <span className="upload-actions__dot" aria-hidden="true" />
            {uploadStatus}
          </span>
          <button
            type="button"
            className="button-ghost upload-actions__remove"
            onClick={handleRemoveClick}
            disabled={interactionDisabled}
          >
            Remove image
          </button>
        </div>
      ) : null}

      {uploadError ? (
        <p className="field-error" role="alert">
          {uploadError}
        </p>
      ) : null}

      <div className="sample-strip">
        <div className="sample-strip__head">
          <p className="sample-strip__title">Sample images</p>
          <span className="sample-strip__count">
            {samplesLoading ? 'Loading…' : `${Math.min(samples.length, SAMPLE_COUNT)} images`}
          </span>
        </div>

        {samplesLoading ? (
          <div className="sample-grid" aria-hidden="true">
            {Array.from({ length: SAMPLE_COUNT }, (_, index) => (
              <span className="sample-skeleton skeleton" key={index} />
            ))}
          </div>
        ) : samples.length > 0 ? (
          <div className="sample-grid">
            {samples.slice(0, SAMPLE_COUNT).map((sample) => (
              <button
                type="button"
                className={`sample${selectedSampleId === sample.id ? ' is-selected' : ''}`}
                key={sample.id}
                onClick={() => handleSampleClick(sample)}
                disabled={interactionDisabled}
                aria-pressed={selectedSampleId === sample.id}
                aria-label={`Use sample image: ${sample.label}`}
                title={sample.label}
              >
                <span className="sample__img">
                  <img src={toDataUri(sample.mime, sample.data)} alt="" loading="lazy" />
                </span>
                <span className="sample__label">{sample.label}</span>
              </button>
            ))}
          </div>
        ) : (
          <p className="sample-empty">Samples unavailable right now — upload your own image.</p>
        )}
      </div>
    </section>
  )
}
