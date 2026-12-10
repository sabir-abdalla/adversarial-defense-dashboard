# Adversarial Defense Dashboard

A full-stack demo of adversarial fragility: a real [FGSM](https://arxiv.org/abs/1412.6572) attack breaks a
CIFAR-10 classifier, and adversarial training puts the prediction back together. The model was trained on CIFAR-10, so it only recognises ten classes: airplane, automobile, bird, cat, deer, dog, frog, horse, ship and truck.

**[Live demo](https://sabir-abdalla.github.io/adversarial-defense-dashboard/)**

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
those values and force-pushes the `gh-pages` branch. Where the execution policy blocks unsigned scripts, run it as
`powershell -NoProfile -ExecutionPolicy Bypass -File scripts/deploy-frontend.ps1`. The API redeploys from `main`
on every push.

The free Render instance spins down when idle, so the first analysis after a quiet spell pays a cold start; the
client allows 90 seconds for it.
