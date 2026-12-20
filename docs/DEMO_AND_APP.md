# Demo and Web Prototype

Two interfaces sit on top of the trained artifacts: a command-line screener and
a local web app. Neither needs a web framework; the app uses the standard
library `ThreadingHTTPServer`.

## CLI screener (`demo.py`)

```bash
.venv/bin/python demo.py                          # dual authentic vs spliced demo
.venv/bin/python demo.py --image path/to/img.jpg  # screen one image
```

It loads Model 2 (and Model 4 when available), prints the risk score and the
decision at the stored threshold, writes an ELA map to `reports/`, and runs the
protection checks. It is the fastest way to see the pipeline work on a new
image.

## Web prototype (`app.py`)

```bash
.venv/bin/python app.py --port 8000
```

Then open `http://localhost:8000`.

### What the page does

- Upload or pick a bundled sample.
- Screen it with Model 2 (classical) and Model 4 (hybrid) and show both scores.
- Render an ELA view and, when the U-Net weights exist, a tamper-probability
  overlay.
- Lock the image in the demo vault: SHA-256 digest plus AES-256-GCM encryption.
- Run a tamper test that flips a stored byte and shows verification failing.
- List the in-memory audit ledger for the session.

### API surface

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Single-page UI |
| `/api/samples` | GET | List bundled demo samples |
| `/api/ledger` | GET | Session audit entries |
| `/api/screen` | POST | Score an uploaded or sample image |
| `/api/vault/lock` | POST | Hash and encrypt the selected image |
| `/api/vault/tamper_test` | POST | Flip a ciphertext byte and verify rejection |

### Model registry

`ModelRegistry` loads whatever artifacts are present and degrades gracefully:

- Model 2 from `models/forensic_detector.joblib`, threshold default `0.360`;
- Model 4 from the hybrid arm, threshold default `0.155`;
- Model 3 ResNet-18 weights for embeddings;
- U-Net weights for the overlay.

Missing weights do not crash the app; the corresponding panel is simply absent.
The vault key is derived from a fixed demo string and is not a security
boundary.

## Notes

- The app is a local demonstration, not a deployed service. It has no auth,
  rate limiting, or TLS.
- Uploaded images are processed in a temporary file and are not persisted.
- GPU is used when `torch.cuda.is_available()`, otherwise CPU.
