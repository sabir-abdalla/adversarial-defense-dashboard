"""End-to-end smoke test for a running Adversarial Defense Dashboard API.

Usage::

    python scripts/smoke_test.py
    python scripts/smoke_test.py --base-url http://127.0.0.1:8000 --epsilon 0.03

Checks the documented contract: health, metrics, samples, and one full
``/api/analyze`` round trip. Uses only the standard library so it can run before
any optional tooling is installed. Exits non-zero on the first failed check.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import urllib.error
import urllib.request
import uuid


def request_json(base_url: str, path: str, *, timeout: float = 120.0) -> dict:
    with urllib.request.urlopen(f"{base_url}{path}", timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def post_multipart(
    base_url: str,
    path: str,
    *,
    files: dict[str, tuple[str, bytes, str]],
    fields: dict[str, str],
    timeout: float = 120.0,
) -> dict:
    boundary = f"----dashboard{uuid.uuid4().hex}"
    body = bytearray()
    for name, value in fields.items():
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode()
        body += f"{value}\r\n".encode()
    for name, (filename, content, mime) in files.items():
        body += f"--{boundary}\r\n".encode()
        body += f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode()
        body += f"Content-Type: {mime}\r\n\r\n".encode()
        body += content
        body += b"\r\n"
    body += f"--{boundary}--\r\n".encode()

    request = urllib.request.Request(
        f"{base_url}{path}",
        data=bytes(body),
        method="POST",
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")
    print(f"  ok   {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--epsilon", type=float, default=0.03)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    print(f"Target: {base}")

    print("\n[1/4] GET /api/health")
    health = request_json(base, "/api/health")
    check(health.get("status") == "ok", "service reports status 'ok'")
    check(bool(health.get("models", {}).get("base")), "standard model is loaded")
    check(bool(health.get("models", {}).get("hardened")), "hardened model is loaded")
    check(len(health.get("classes", [])) == 10, "10 classes are exposed")

    print("\n[2/4] GET /api/metrics")
    metrics = request_json(base, "/api/metrics")
    check(metrics.get("dataset") == "CIFAR-10", "metrics describe the CIFAR-10 benchmark")
    base_adversarial = float(metrics["base"]["adversarial_accuracy"])
    hardened_adversarial = float(metrics["hardened"]["adversarial_accuracy"])
    check(
        hardened_adversarial > base_adversarial,
        f"defence improves accuracy under attack ({base_adversarial:.1%} -> {hardened_adversarial:.1%})",
    )

    print("\n[3/4] GET /api/samples")
    samples = request_json(base, "/api/samples").get("samples", [])
    check(len(samples) > 0, f"{len(samples)} sample images are available")
    sample = samples[0]
    image_bytes = base64.b64decode(sample["data"])
    check(image_bytes.startswith(b"\x89PNG"), "sample payload decodes to a PNG")

    print(f"\n[4/4] POST /api/analyze (sample '{sample['label']}', epsilon={args.epsilon})")
    result = post_multipart(
        base,
        "/api/analyze",
        files={"file": ("sample.png", image_bytes, "image/png")},
        fields={"epsilon": str(args.epsilon), "true_label": sample["label"]},
    )
    for key in ("request_id", "images", "predictions", "verdict"):
        check(key in result, f"response contains '{key}'")
    for key in ("original", "adversarial", "perturbation"):
        check(key in result["images"], f"images.{key} present")
        check(len(base64.b64decode(result["images"][key]["data"])) > 0, f"images.{key} decodes")
    for key in ("clean", "adversarial", "hardened"):
        prediction = result["predictions"][key]
        check("label" in prediction and "confidence" in prediction, f"predictions.{key} has label + confidence")
        check(0.0 <= float(prediction["confidence"]) <= 1.0, f"predictions.{key}.confidence in [0, 1]")

    verdict = result["verdict"]
    print("\nResult")
    print(f"  clean        -> {result['predictions']['clean']['label']} "
          f"({result['predictions']['clean']['confidence']:.2%})")
    print(f"  attacked     -> {result['predictions']['adversarial']['label']} "
          f"({result['predictions']['adversarial']['confidence']:.2%})")
    print(f"  hardened     -> {result['predictions']['hardened']['label']} "
          f"({result['predictions']['hardened']['confidence']:.2%})")
    print(f"  attack       -> {'succeeded' if verdict['attack_succeeded'] else 'failed'}")
    print(f"  defence      -> {'recovered' if verdict['defense_recovered'] else 'did not recover'}")
    check(float(verdict["linf"]) <= args.epsilon + 1e-6, "L-infinity distance respects the budget")

    print("\nAll checks passed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except urllib.error.HTTPError as exc:
        print(f"HTTP {exc.code}: {exc.read().decode('utf-8', 'replace')[:400]}", file=sys.stderr)
        raise SystemExit(1) from exc
    except urllib.error.URLError as exc:
        print(f"Could not reach the API: {exc.reason}", file=sys.stderr)
        raise SystemExit(1) from exc
