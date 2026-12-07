# Adversarial Defense Dashboard

A full-stack demo of adversarial fragility: a real [FGSM](https://arxiv.org/abs/1412.6572) attack breaks a
CIFAR-10 classifier, and adversarial training puts the prediction back together.

![The dashboard after a successful attack: cat → dog on the standard model, recovered as cat by the hardened model](docs/screenshot-results.png)

## What it does

Upload an image (or pick a built-in sample), choose an L∞ budget, and the dashboard tells a three-step story:

1. **Classify.** A small CNN labels the image. It reaches **82.85%** accuracy on clean CIFAR-10 test images.
2. **Attack.** FGSM perturbs the image within ε = 0.03 (≈ 8/255 per channel — invisible to the eye). Accuracy
   collapses to **2.2%**, and **97.4%** of the images the model had right are flipped to another class.
3. **Defend.** The same architecture, fine-tuned on adversarially perturbed batches, re-scores the attacked image
   and keeps **31.05%** accuracy — a **14×** improvement — while giving up roughly 10 points of clean accuracy
   (72.25%).

The API returns the original, adversarial and amplified-perturbation images alongside per-model labels,
confidences and top-3 probabilities, so the UI can show the flip and the recovery side by side.

## What it tests

Two separate claims: **the model's robustness** and **the API contract**.

**Robustness.** Measured over 2,000 CIFAR-10 test images, with both models attacked white-box at ε = 0.03:

| Model | Clean accuracy | Accuracy under FGSM (ε = 0.03) | Attack success rate |
|---|---|---|---|
| Standard | **82.85%** | 2.20% | 97.40% |
| Hardened (adversarial training) | 72.25% | **31.05%** | 57.02% |

The same measurement across budgets:

| ε | 0.000 | 0.005 | 0.010 | 0.020 | 0.030 | 0.050 | 0.080 |
|---|---|---|---|---|---|---|---|
| Standard | 82.9% | 46.6% | 21.2% | 5.2% | 2.2% | 1.2% | 1.1% |
| Hardened | 72.3% | 64.3% | 56.0% | 41.6% | 31.1% | 17.9% | 9.1% |

These come from [`metrics.json`](backend/ml/saved_models/metrics.json), produced by `python -m ml.evaluate`.

**API contract.** [`scripts/smoke_test.py`](scripts/smoke_test.py) asserts, against a running server:

- `/api/health` reports `ok`, both checkpoints loaded, and the 10 CIFAR-10 classes;
- `/api/metrics` shows the hardened model beating the standard one under attack;
- `/api/samples` returns PNGs that actually decode;
- `/api/analyze` returns the three images and the three prediction objects, with confidences in `[0, 1]`;
- the realised L∞ distance never exceeds the requested ε.

**What it does not test.** Stronger attacks (PGD, C&W), black-box or transfer attacks, physical-world
perturbations, or poisoning. A defence validated only against FGSM can look stronger than it is — see
[the caveats](#why-the-hardened-number-is-31-and-not-90).

## How it works

### The attack

FGSM linearises the loss around the input and moves every pixel by a fixed step in the direction that makes the
model more wrong:

```
x' = clip(x + ε · sign(∇ₓ J(θ, x, y)), 0, 1)
```

`ε` is measured in normalised pixel space, so `ε = 0.03` moves each channel of every pixel by at most 3% of full
scale. The whole attack is **one forward pass and one gradient** — which is why it is the classic first
demonstration of adversarial fragility.

Implementation: [`backend/ml/attack.py`](backend/ml/attack.py).

### The defence

Adversarial training generates FGSM examples on the fly and optimises on a 50/50 mix of clean and perturbed
batches:

```
loss = 0.5 · CE(f(x), y) + 0.5 · CE(f(x'), y)
```

Implementation: [`backend/ml/defense.py`](backend/ml/defense.py).

### Why the hardened number is 31% and not 90%

31% robust accuracy is a real, measured improvement, not immunity. Three honest caveats:

- FGSM is a **single-step** attack. Training only on FGSM examples transfers poorly to stronger attacks (PGD,
  random-start FGSM), which would drive even this hardened model much lower.
- Robustness trades off against clean accuracy — the hardened model gives up ~10 points on unperturbed images.
- Three epochs of adversarial fine-tuning on a 454k-parameter CPU model is a demo-scale budget, not a research
  result. More epochs, a larger training ε, multi-ε mixes or PGD training all push the robust number higher.

The dashboard shows *why* robustness is hard, which is the point.

## How to run it

**Hosted — nothing to install:**

| | URL |
|---|---|
| Dashboard | https://sabir-abdalla.github.io/adversarial-defense-dashboard/ |
| API docs (Swagger) | https://adversarial-defense-api-f2px.onrender.com/docs |
| API health | https://adversarial-defense-api-f2px.onrender.com/api/health |

The free Render instance sleeps when idle, so the first analysis after a quiet spell can take 40–60 s. The UI
allows 90 s and shows "Backend online" once the API answers.

**Docker — the whole stack in one command:**

```bash
docker compose up --build
```

| Service | URL |
|---|---|
| Dashboard | http://localhost:3000 |
| API docs (Swagger) | http://localhost:8000/docs |
| API health | http://localhost:8000/api/health |

The frontend container serves the built React app through nginx and proxies `/api` to the backend container.
The backend image installs CPU-only PyTorch and ships the trained checkpoints in `backend/ml/saved_models`.

**Local — prerequisites:** Python 3.11–3.15, Node `^20.19 || >=22.12` (Vite 7), and ~1 GB of disk for PyTorch.

```powershell
# 1. Backend dependencies into .venv
pwsh -NoProfile -File scripts/setup-dev.ps1

# 2. (Optional) retrain both models - checkpoints are already committed
pwsh -NoProfile -File scripts/train-models.ps1

# 3. Run the API on http://127.0.0.1:8000
cd backend
..\.venv\Scripts\python.exe -m uvicorn main:app --reload --port 8000

# 4. In a second terminal, run the dashboard on http://127.0.0.1:5173
cd frontend
npm install
npm run dev
```

Vite proxies `/api` to `127.0.0.1:8000` in both `dev` and `preview` mode.

**Check it works** — one command, standard library only, against a locally running API:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test.py
```

```
[4/4] POST /api/analyze (sample 'cat', epsilon=0.03)
  ...
Result
  clean        -> cat (93.93%)
  attacked     -> dog (76.34%)
  hardened     -> cat (28.28%)
  attack       -> succeeded
  defence      -> recovered
```

Exit code 0 means every contract check passed; a non-zero exit prints the failing assertion. To check the
deployment instead of localhost:

```powershell
.\.venv\Scripts\python.exe scripts\smoke_test.py --base-url https://adversarial-defense-api-f2px.onrender.com
```

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Model readiness, device, class list, dataset |
| `GET` | `/api/metrics` | Precomputed robustness metrics + ε sweep |
| `GET` | `/api/samples` | 12 test images that the standard model misclassifies under FGSM |
| `POST` | `/api/analyze` | `multipart/form-data`: `file`, optional `epsilon` (default `0.03`), optional `true_label` |

```bash
curl -X POST http://127.0.0.1:8000/api/analyze \
  -F "file=@cat.png" \
  -F "epsilon=0.03"
```

Response (trimmed):

```json
{
  "request_id": "9f0c…",
  "epsilon": 0.03,
  "dataset": "CIFAR-10",
  "image_size": 32,
  "classes": ["airplane", "…", "truck"],
  "images": {
    "original":     {"mime": "image/png", "data": "iVBORw0KG…"},
    "adversarial":  {"mime": "image/png", "data": "iVBORw0KG…"},
    "perturbation": {"mime": "image/png", "data": "iVBORw0KG…"}
  },
  "predictions": {
    "clean":       {"label": "cat", "index": 3, "confidence": 0.9393, "correct": true,  "top_k": ["…"]},
    "adversarial": {"label": "dog", "index": 5, "confidence": 0.7634, "correct": false, "top_k": ["…"]},
    "hardened":    {"label": "cat", "index": 3, "confidence": 0.2828, "correct": true,  "top_k": ["…"]}
  },
  "verdict": {
    "true_label": "cat",
    "attack_succeeded": true,
    "defense_recovered": true,
    "epsilon": 0.03,
    "linf": 0.03
  }
}
```

Notes:

- `correct` is `null` unless the client supplies `true_label` (the built-in samples do). For arbitrary uploads
  there is no ground truth, so the UI shows them as unscored.
- `verdict.attack_succeeded` compares the adversarial prediction with the clean prediction;
  `verdict.defense_recovered` compares the hardened prediction with the clean one.
- Images are base64 PNG **without** a `data:` prefix.
- Errors return `{"detail": "…"}` with 4xx/5xx; uploads are limited to 8 MB and 40 megapixels.

## Retraining

```powershell
cd backend
..\.venv\Scripts\python.exe -m ml.train_base --epochs 8          # ~6 min on 8 CPU threads
..\.venv\Scripts\python.exe -m ml.defense --epochs 3             # ~6 min (generates attacks on the fly)
..\.venv\Scripts\python.exe -m ml.evaluate --test-limit 2000     # metrics.json + samples.json
```

Useful flags: `--subset N` to cap the training split, `--test-limit N`, `--threads N`, `--epsilon`, `--seed`.
`scripts/train-models.ps1` chains all three steps.

**Data.** CIFAR-10 is downloaded once into `backend/ml/data` (170 MB) from the official archive, trying a fast
Google mirror first and the university host second. If neither is reachable, the pipeline falls back to a
deterministic synthetic "coloured shapes" dataset so training still runs end to end; the API reads the class
names and dataset label from `model_meta.json`, so the UI adapts.

**Artifacts** in `backend/ml/saved_models/`:

| File | Contents |
|---|---|
| `base_model.pt` | Standard model weights (~1.8 MB) |
| `hardened_model.pt` | Adversarially trained weights |
| `model_meta.json` | Dataset, class names, input size, accuracy, training duration |
| `metrics.json` | Clean/attacked accuracy, attack success rate, ε sweep |
| `samples.json` | Twelve demo images with labels (PNG base64) |

## Project structure

```text
adversarial-defense-dashboard/
├── docker-compose.yml
├── README.md
├── backend/
│   ├── Dockerfile
│   ├── requirements.txt
│   ├── main.py                 # FastAPI app, lifespan model loading, CORS
│   ├── api/routes.py           # /api/health, /metrics, /samples, /analyze
│   ├── core/
│   │   ├── config.py           # env-driven settings
│   │   ├── model_loader.py     # loads both checkpoints + metadata once
│   │   └── inference.py        # clean → FGSM → hardened pipeline (HTTP-free)
│   └── ml/
│       ├── model.py            # SmallCifarCNN (normalisation baked in)
│       ├── dataset.py          # CIFAR-10 loader, mirrors, synthetic fallback
│       ├── attack.py           # FGSM, top-k, accuracy, attack success rate
│       ├── train_base.py       # trains the standard model
│       ├── defense.py          # adversarial training
│       ├── evaluate.py         # metrics.json + samples.json
│       ├── image_ops.py        # decode/encode, perturbation visualisation
│       └── saved_models/       # .pt checkpoints + JSON artefacts
├── frontend/
│   ├── Dockerfile              # node build → nginx serve
│   ├── nginx.conf              # SPA fallback + /api proxy
│   ├── package.json
│   ├── vite.config.js
│   └── src/
│       ├── App.jsx             # state machine: empty → loading → result/error
│       ├── index.css           # design tokens + component styles
│       ├── components/         # ImageUploader, ControlPanel, ImageComparison,
│       │                       # ResultCard, StatCard
│       └── services/api.js     # axios client + error normalisation
├── scripts/
│   ├── setup-dev.ps1           # venv + dependencies
│   ├── train-models.ps1        # base → defence → evaluate
│   └── smoke_test.py           # end-to-end API contract check
└── docs/                       # screenshots used above
```

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_DIR` | `backend/ml/saved_models` | Where checkpoints and JSON artefacts live |
| `DEFAULT_EPSILON` | `0.03` | Suggested budget exposed to clients |
| `MAX_EPSILON` | `0.10` | Hard limit accepted by `/api/analyze` |
| `MAX_UPLOAD_BYTES` | `8388608` | Upload size cap (8 MB) |
| `MAX_UPLOAD_PIXELS` | `40000000` | Decompression-bomb guard |
| `TORCH_THREADS` | `0` (torch default) | CPU threads for inference |
| `CORS_ORIGINS` | localhost dev ports | Comma-separated allowlist of browser origins |
| `RATE_LIMIT_PER_MINUTE` | `30` | Per-IP cap on `POST /api/*` |
| `LOG_LEVEL` | `info` | Python logging level |

## Deployment and security

| Part | Host | URL |
|---|---|---|
| Dashboard | GitHub Pages (`gh-pages` branch) | https://sabir-abdalla.github.io/adversarial-defense-dashboard/ |
| API | Render (`render.yaml`, Docker, free tier) | https://adversarial-defense-api-f2px.onrender.com |

The frontend is a static build served from a subpath, so two values are baked in at build time: the asset base
path and the API's absolute URL. Rebuild and republish it with `scripts/deploy-frontend.ps1`, which builds with
those values and force-pushes the `gh-pages` branch. The API redeploys from `main` on every push.

The free Render instance spins down when idle, so the first analysis after a quiet spell pays a cold start; the
client allows 90 seconds for it.

**No secrets in the repository.** Nothing in this repo authenticates to anything: the API has no third-party
credentials, and the only deployment value in the frontend is `VITE_API_BASE_URL`, which is a public URL. `.env`,
`.env.*`, `*.pem`, `*.key` and `secrets.json` are git-ignored, and the committed `render.yaml` contains only
non-secret settings. Render environment variables are set in the Render dashboard, never in Git.

**The API is public, so it is bounded.** There is no login by design — it is a demo — so the guard rails are:

| Control | Setting |
|---|---|
| Per-IP rate limit on analysis | 30 requests/minute (HTTP 429 with `Retry-After`) |
| Upload size | 8 MB |
| Decompression guard | 40 megapixels |
| Perturbation budget | ε ≤ 0.10 |
| CORS | explicit origin allowlist, never `*` |
| Container | runs as unprivileged `appuser` |
| Storage | uploads decoded in memory, never written to disk |

**Operational hygiene.** Rotate any Render API key or GitHub token that has been pasted into a chat or ticket;
they are bearer credentials. Never put a token in a remote URL (`https://user:token@github.com/...`) — it persists
in `.git/config`.

## Design decisions

**PyTorch instead of TensorFlow.** The brief sketched `.keras`/`.h5` artefacts. This build uses PyTorch because
the interpreters available here (3.15, 3.14, 3.11) have **no TensorFlow wheel**, while `torch` ships `cp315`
wheels — and FGSM needs exactly one gradient call, which both frameworks do identically. Checkpoints are
`.pt` state dicts; swapping the framework would only touch `ml/model.py`, `train_base.py` and `defense.py`.

**Normalisation lives inside the model.** `SmallCifarCNN.forward` applies the CIFAR mean/std itself, so tensors
crossing the API and the attack code are always in `[0, 1]`. That makes ε directly interpretable and prevents a
classic bug where an attack is generated in normalised space and then clipped in pixel space.

**32×32 inputs.** The classifier is a CIFAR-10 model, so uploads are resized (shorter edge → 32 px, then centre
crop) rather than squashed. Photos of arbitrary scenes will be classified poorly — and that is honest: the demo
shows adversarial fragility, not general-purpose vision. The UI renders the images with `image-rendering:
pixelated` so the attack is visible at panel size.

**CPU-first, small model.** 454k parameters, ~1,200 images/s for training and ~3,500 images/s for inference on a
laptop CPU. Training both models takes about 12 minutes; no GPU is required anywhere.

**Three-hue interface.** The UI uses exactly three colours — a blue-ink main hue for structure, a muted teal
secondary for "correct / defended", and a muted amber accent for "attack / misclassified". There is no fourth hue
anywhere, including the noise visualisation, which paints positive pixel deltas amber and negative ones teal.
Surfaces are flat: no pills, badges, gradients, shadows-as-decoration or bordered cards; colour is always paired
with a word ("Correct", "Misclassified", "Attack succeeded"), never used alone to carry meaning.

**Metrics are precomputed, not per-request.** `/api/metrics` serves a snapshot measured over 2,000 test images so
the dashboard loads instantly; `/api/analyze` stays a single-image white-box attack.

**Scope and safety.** This is a teaching demo with no authentication, no persistence and no rate limiting; it is
meant to run on localhost. Uploads are validated (MIME, size, decodability) and processed in memory — nothing is
written to disk.

## Verification status

What was actually exercised while building this:

- `scripts/smoke_test.py` — full contract check against a live backend: health, metrics, samples, and an
  `/api/analyze` round trip (cat → dog → cat).
- `npm run build` — production bundle builds (Vite 7.2.2, 85 modules).
- Headless Chrome render of the built bundle against the live API — empty state and completed-analysis state
  (the screenshot above).
- Training and evaluation runs whose console output produced the numbers in this README.

What was **not** exercised: `docker compose up` (Docker is not installed on the machine this was built on). The
compose file, Dockerfiles and nginx config follow the same contract that was verified locally, but the image
build itself is unverified.

## Credits

CIFAR-10 (Krizhevsky, 2009) via the official archive · FGSM: Goodfellow, Shlens & Szegedy (2014) ·
PyTorch, FastAPI, React, Vite.
