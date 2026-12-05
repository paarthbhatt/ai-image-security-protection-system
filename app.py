#!/usr/bin/env python3
"""Interactive Web Prototype for the AI-Based Image Security and Protection System.

Zero extra web-framework dependencies (uses Python standard library ThreadingHTTPServer).
Wires directly into:
  - Model 2: Classical Forensics HistGBDT (143 features)
  - Model 3: Fine-tuned ResNet-18 (224x224 RGB -> 512D embedding + deep score)
  - Model 4: Late-Fusion Hybrid HistGBDT (655D = 512D deep + 143D forensic)
  - U-Net:   7.7M-param Semantic Segmentation (256x256 tamper heatmap overlay)
  - Crypto:  SHA-256 digest + AES-256-GCM AEAD Vault & bit-flip tamper verification

Run:
    .venv/bin/python app.py --port 8000
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import tempfile
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import torch
from PIL import Image, ImageChops, ImageEnhance
from torchvision import models, transforms

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from features import _extract_one
from protection import decrypt_bytes, encrypt_bytes
from segmentation_unet import UNet

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _pil_to_b64_png(img: Image.Image) -> str:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _make_ela_image(orig: Image.Image, quality: int = 90, scale: float = 15.0) -> Image.Image:
    rgb = orig.convert("RGB")
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf)
    diff = ImageChops.difference(rgb, resaved)
    extrema = diff.getextrema()
    max_diff = max(ex[1] for ex in extrema)
    factor = scale if max_diff == 0 else min(scale, 255.0 / max_diff)
    return ImageEnhance.Brightness(diff).enhance(factor)


def _make_unet_overlay(orig: Image.Image, prob_map: np.ndarray) -> tuple[Image.Image, float]:
    """Blend predicted 256x256 tamper probability map as a red overlay onto the original image."""
    w, h = orig.size
    mask_u8 = np.clip(prob_map * 255.0, 0, 255).astype(np.uint8)
    mask_resized = Image.fromarray(mask_u8, mode="L").resize((w, h), Image.Resampling.BILINEAR)
    mask_arr = np.asarray(mask_resized, dtype=np.float32) / 255.0

    base = np.asarray(orig.convert("RGB"), dtype=np.float32)
    red_tint = np.zeros_like(base)
    red_tint[..., 0] = 255.0  # pure red highlight
    alpha = (mask_arr[..., None] * 0.65) * (mask_arr[..., None] > 0.25)
    blended = np.clip(base * (1.0 - alpha) + red_tint * alpha, 0, 255).astype(np.uint8)
    flagged_pct = float((prob_map >= 0.5).mean() * 100.0)
    return Image.fromarray(blended), flagged_pct


class ModelRegistry:
    """Loads all trained AI models once and serves thread-safe inference."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.lock = threading.Lock()
        self.vault_key = hashlib.sha256(b"prototype-demo-aes256-gcm-key").digest()

        # Model 2
        m2_path = PROJECT_ROOT / "models" / "forensic_detector.joblib"
        self.m2_data = joblib.load(m2_path) if m2_path.exists() else None
        self.m2_thresh = float(self.m2_data.get("threshold", 0.360)) if self.m2_data else 0.360

        # Model 4
        m4_path = PROJECT_ROOT / "models" / "arms" / "hybrid" / "hybrid_detector.joblib"
        self.m4_data = joblib.load(m4_path) if m4_path.exists() else None
        self.m4_thresh = float(self.m4_data.get("threshold", 0.155)) if self.m4_data else 0.155

        # Model 3 (ResNet-18 classifier + 512D embedding)
        self.m3_full = None
        self.m3_embed = None
        m3_path = PROJECT_ROOT / "reports" / "arms" / "deep_resnet" / "resnet18.pt"
        if m3_path.exists():
            payload = torch.load(m3_path, map_location=self.device, weights_only=False)
            state_dict = payload["state_dict"] if "state_dict" in payload else payload
            full = models.resnet18(weights=None)
            full.fc = torch.nn.Linear(full.fc.in_features, 1)
            full.load_state_dict(state_dict)
            full.eval()
            self.m3_full = full.to(self.device)

            emb = models.resnet18(weights=None)
            emb.fc = torch.nn.Linear(emb.fc.in_features, 1)
            emb.load_state_dict(state_dict)
            emb.fc = torch.nn.Identity()
            emb.eval()
            self.m3_embed = emb.to(self.device)

        # U-Net (7.7M params)
        self.unet = None
        unet_path = PROJECT_ROOT / "reports" / "arms" / "segmentation_unet" / "unet_best.pt"
        if unet_path.exists():
            net = UNet(in_channels=3, out_channels=1)
            net.load_state_dict(torch.load(unet_path, map_location=self.device, weights_only=True))
            net.eval()
            self.unet = net.to(self.device)

        self.tf_224 = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
        self.tf_256 = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])

        self.ledger: list[dict] = []
        self.records_by_id: dict[str, dict] = {}
        self._next_id = 101

    def list_samples(self) -> list[dict]:
        candidates = [
            ("au_1", "Authentic: Animal (Au_ani_00001.jpg)", "Authentic",
             PROJECT_ROOT / "data" / "real" / "casia2" / "Au" / "Au_ani_00001.jpg"),
            ("au_2", "Authentic: Architecture (Au_arc_00018.jpg)", "Authentic",
             PROJECT_ROOT / "data" / "real" / "casia2" / "Au" / "Au_arc_00018.jpg"),
            ("tp_1", "Tampered: Copy-Move/Splice (Tp_D_CNN_..._11105.jpg)", "Tampered",
             PROJECT_ROOT / "data" / "real" / "casia2" / "Tp" / "Tp_D_CNN_M_B_nat00056_nat00099_11105.jpg"),
            ("tp_2", "Tampered: Spliced Scene (Tp_S_NRN_..._10842.jpg)", "Tampered",
             PROJECT_ROOT / "data" / "real" / "casia2" / "Tp" / "Tp_S_NRN_S_N_arc00013_art00076_10842.jpg"),
        ]
        out = []
        for sid, label, gt, path in candidates:
            if path.is_file():
                out.append({"id": sid, "label": label, "ground_truth": gt, "path": str(path)})
        return out

    def screen_bytes(self, filename: str, raw_bytes: bytes) -> dict:
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_EXTS:
            raise ValueError(f"Unsupported format '{ext}'. Allowed: {sorted(ALLOWED_EXTS)}")

        sha256_hex = hashlib.sha256(raw_bytes).hexdigest()
        pil_img = Image.open(BytesIO(raw_bytes))
        width, height = pil_img.size
        rgb_img = pil_img.convert("RGB")

        # Write temporary file for _extract_one (expects a file path)
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)

        try:
            t0 = time.perf_counter()
            forensic_vec = _extract_one(str(tmp_path))
            t_feat_ms = (time.perf_counter() - t0) * 1000.0
        finally:
            tmp_path.unlink(missing_ok=True)

        with self.lock:
            m2_prob = None
            t_m2_ms = 0.0
            if self.m2_data is not None:
                t1 = time.perf_counter()
                m2_prob = float(self.m2_data["model"].predict_proba(forensic_vec.reshape(1, -1))[0, 1])
                t_m2_ms = (time.perf_counter() - t1) * 1000.0 + t_feat_ms

            m3_prob = None
            m4_prob = None
            t_m4_ms = 0.0
            if self.m3_full is not None and self.m3_embed is not None:
                t2 = time.perf_counter()
                tensor_224 = self.tf_224(rgb_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    logit = self.m3_full(tensor_224).squeeze().item()
                    m3_prob = float(1.0 / (1.0 + np.exp(-logit)))
                    deep_512 = self.m3_embed(tensor_224).cpu().numpy().reshape(1, -1)
                if self.m4_data is not None:
                    hybrid_655 = np.hstack([deep_512, forensic_vec.reshape(1, -1)])
                    m4_prob = float(self.m4_data["model"].predict_proba(hybrid_655)[0, 1])
                t_m4_ms = (time.perf_counter() - t2) * 1000.0 + t_feat_ms

            unet_overlay_b64 = None
            unet_flagged_pct = 0.0
            t_unet_ms = 0.0
            if self.unet is not None:
                t3 = time.perf_counter()
                tensor_256 = self.tf_256(rgb_img).unsqueeze(0).to(self.device)
                with torch.no_grad():
                    logits = self.unet(tensor_256)
                    prob_map = torch.sigmoid(logits).squeeze().cpu().numpy()
                overlay_img, unet_flagged_pct = _make_unet_overlay(rgb_img, prob_map)
                unet_overlay_b64 = _pil_to_b64_png(overlay_img)
                t_unet_ms = (time.perf_counter() - t3) * 1000.0

            ela_img = _make_ela_image(rgb_img)

            final_prob = m4_prob if m4_prob is not None else (m2_prob or 0.0)
            final_thresh = self.m4_thresh if m4_prob is not None else self.m2_thresh
            verdict = "TAMPERED" if final_prob >= final_thresh else "AUTHENTIC"

            rec_id = f"IMG-{self._next_id}"
            self._next_id += 1
            record = {
                "record_id": rec_id,
                "filename": Path(filename).name,
                "dimensions": f"{width}x{height}",
                "size_bytes": len(raw_bytes),
                "sha256": sha256_hex,
                "verdict": verdict,
                "model2_prob": m2_prob,
                "model2_thresh": self.m2_thresh,
                "model2_ms": round(t_m2_ms, 1),
                "model3_prob": m3_prob,
                "model4_prob": m4_prob,
                "model4_thresh": self.m4_thresh,
                "model4_ms": round(t_m4_ms, 1),
                "unet_ms": round(t_unet_ms, 1),
                "unet_flagged_pct": round(unet_flagged_pct, 2),
                "vault_locked": False,
                "vault_nonce": None,
                "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            }
            self.records_by_id[rec_id] = {"meta": record, "raw_bytes": raw_bytes, "nonce": None, "ciphertext": None}
            self.ledger.insert(0, record)

        return {
            **record,
            "device": f"{self.device} ({torch.cuda.get_device_name(0) if self.device.type == 'cuda' else 'CPU'})",
            "original_b64": _pil_to_b64_png(rgb_img),
            "ela_b64": _pil_to_b64_png(ela_img),
            "unet_b64": unet_overlay_b64,
        }

    def lock_vault(self, rec_id: str) -> dict:
        with self.lock:
            entry = self.records_by_id.get(rec_id)
            if not entry:
                raise KeyError(f"Record {rec_id} not found")
            nonce, ciphertext = encrypt_bytes(entry["raw_bytes"], self.vault_key)
            recovered = decrypt_bytes(nonce, ciphertext, self.vault_key)
            if recovered != entry["raw_bytes"]:
                raise RuntimeError("AES-GCM round-trip mismatch")
            entry["nonce"] = nonce
            entry["ciphertext"] = ciphertext
            entry["meta"]["vault_locked"] = True
            entry["meta"]["vault_nonce"] = nonce.hex()
            return {
                "record_id": rec_id,
                "vault_locked": True,
                "nonce_hex": nonce.hex(),
                "ciphertext_bytes": len(ciphertext),
                "round_trip_verified": True,
            }

    def tamper_test(self, rec_id: str) -> dict:
        with self.lock:
            entry = self.records_by_id.get(rec_id)
            if not entry:
                raise KeyError(f"Record {rec_id} not found")
            raw = entry["raw_bytes"]
            expected_sha = entry["meta"]["sha256"]

            # 1-bit flip on raw file bytes
            mutated_raw = bytearray(raw)
            mutated_raw[len(mutated_raw) // 2] ^= 0x01
            mutated_sha = hashlib.sha256(mutated_raw).hexdigest()
            sha_rejected = (mutated_sha != expected_sha)

            # 1-bit flip on AES-GCM ciphertext
            nonce, ct = (entry["nonce"], entry["ciphertext"]) if entry["ciphertext"] else encrypt_bytes(raw, self.vault_key)
            mutated_ct = bytearray(ct)
            mutated_ct[-1] ^= 0x01
            aes_rejected = False
            try:
                decrypt_bytes(nonce, bytes(mutated_ct), self.vault_key)
            except Exception:
                aes_rejected = True

            return {
                "record_id": rec_id,
                "expected_sha256": expected_sha[:24] + "...",
                "mutated_sha256": mutated_sha[:24] + "...",
                "sha256_tamper_rejected": sha_rejected,
                "aes_gcm_tag_rejected": aes_rejected,
            }


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI-Based Image Security & Protection System — Working Prototype</title>
  <style>
    :root {
      --bg: #0b1120; --card: #111827; --border: #1f2937; --text: #f1f5f9;
      --muted: #94a3b8; --primary: #3b82f6; --green: #10b981; --red: #ef4444; --amber: #f59e0b;
    }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--text); }
    header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #0f172a; }
    h1 { margin: 0; font-size: 18px; }
    .sub { font-size: 12px; color: var(--muted); margin-top: 2px; }
    .wrap { max-width: 1240px; margin: 0 auto; padding: 20px; display: grid; gap: 18px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 16px; }
    .row { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; }
    button, label.btn {
      background: var(--primary); color: #fff; border: none; border-radius: 6px; padding: 8px 14px;
      font-size: 13px; font-weight: 600; cursor: pointer; display: inline-flex; align-items: center; gap: 6px;
    }
    button.sec { background: #1e293b; border: 1px solid #334155; color: var(--text); }
    button.ok { background: var(--green); }
    button.warn { background: var(--amber); color: #111; }
    button:disabled { opacity: 0.5; cursor: wait; }
    input[type=file] { display: none; }
    .metrics { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
    .kpi { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 12px; }
    .kpi .lbl { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: .04em; }
    .kpi .val { font-size: 22px; font-weight: 700; margin-top: 4px; font-variant-numeric: tabular-nums; }
    .badge { display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; }
    .badge.auth { background: rgba(16,185,129,.15); color: #34d399; border: 1px solid #059669; }
    .badge.tamp { background: rgba(239,68,68,.15); color: #f87171; border: 1px solid #dc2626; }
    .tri { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px; }
    .viewport { background: #0f172a; border: 1px solid var(--border); border-radius: 8px; padding: 10px; text-align: center; }
    .viewport img { max-width: 100%; max-height: 280px; border-radius: 6px; object-fit: contain; }
    .viewport .cap { font-size: 12px; color: var(--muted); margin-top: 6px; }
    table { width: 100%; border-collapse: collapse; font-size: 12px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    code { font-family: ui-monospace, monospace; font-size: 11px; color: #93c5fd; }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>AI-Based Image Security &amp; Protection System — Live Prototype</h1>
      <div class="sub">Group 41 · 143D Forensic Features + ResNet-18 (512D) + Model 4 Late-Fusion (655D) + U-Net + SHA-256 / AES-256-GCM</div>
    </div>
    <div id="device-tag" class="sub">Ready</div>
  </header>

  <div class="wrap">
    <!-- Controls -->
    <div class="card">
      <div class="row">
        <label class="btn" for="file-input">Upload Image (JPG/PNG/BMP/TIF)</label>
        <input id="file-input" type="file" accept=".jpg,.jpeg,.png,.bmp,.tif,.tiff" />
        <span class="sub" style="margin:0 4px;">or test a real CASIA v2.0 sample:</span>
        <div id="sample-btns" class="row"></div>
      </div>
      <div id="status-line" class="sub" style="margin-top:10px;">Select a sample or upload any image to run full screening, pixel localization, and cryptographic verification.</div>
    </div>

    <!-- Results Panel -->
    <div id="results-panel" style="display:none;" class="wrap" style="padding:0;">
      <div class="card">
        <div class="row" style="justify-content:space-between; margin-bottom:12px;">
          <div>
            <strong id="res-name" style="font-size:16px;"></strong>
            <span id="res-meta" class="sub" style="margin-left:8px;"></span>
          </div>
          <span id="res-verdict" class="badge"></span>
        </div>

        <div class="metrics">
          <div class="kpi"><div class="lbl">Model 2 (143D Forensics)</div><div class="val" id="k-m2">—</div><div class="sub" id="k-m2-sub"></div></div>
          <div class="kpi"><div class="lbl">Model 3 (ResNet-18 Deep)</div><div class="val" id="k-m3">—</div><div class="sub">224×224 RGB backbone</div></div>
          <div class="kpi"><div class="lbl">Model 4 (655D Hybrid)</div><div class="val" id="k-m4">—</div><div class="sub" id="k-m4-sub"></div></div>
          <div class="kpi"><div class="lbl">U-Net Localisation</div><div class="val" id="k-unet">—</div><div class="sub" id="k-unet-sub"></div></div>
        </div>

        <div class="row" style="margin-top:14px; padding-top:12px; border-top:1px solid var(--border); justify-content:space-between;">
          <div>
            <span class="sub">SHA-256 Digest: </span><code id="res-sha"></code>
            <span id="vault-info" class="sub" style="margin-left:10px;"></span>
          </div>
          <div class="row">
            <button class="ok" id="btn-lock" onclick="lockVault()">Lock in AES-256-GCM Vault</button>
            <button class="warn" id="btn-tamper" onclick="tamperTest()">Run 1-Bit Tamper Test</button>
          </div>
        </div>
        <div id="crypto-log" class="sub" style="margin-top:8px; color:#34d399;"></div>
      </div>

      <!-- Triple Viewport -->
      <div class="card">
        <div style="font-weight:600; font-size:14px; margin-bottom:10px;">Triple-Viewport Forensic Inspector</div>
        <div class="tri">
          <div class="viewport"><img id="img-orig" /><div class="cap">1. Original Input Image</div></div>
          <div class="viewport"><img id="img-ela" /><div class="cap">2. Error Level Analysis (JPEG Q90 Residual)</div></div>
          <div class="viewport"><img id="img-unet" /><div class="cap">3. U-Net Pixel Tamper Mask Overlay</div></div>
        </div>
      </div>
    </div>

    <!-- Audit Ledger -->
    <div class="card">
      <div style="font-weight:600; font-size:14px; margin-bottom:8px;">Cryptographic &amp; Forensic Audit Ledger</div>
      <table>
        <thead>
          <tr><th>ID</th><th>Filename</th><th>Model 2</th><th>Model 4</th><th>Verdict</th><th>SHA-256 (Prefix)</th><th>AES-256-GCM Vault</th><th>Time</th></tr>
        </thead>
        <tbody id="ledger-body">
          <tr><td colspan="8" class="sub">No images screened yet in this session.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    let currentId = null;

    async function loadSamples() {
      const res = await fetch('/api/samples');
      const samples = await res.json();
      const box = document.getElementById('sample-btns');
      box.innerHTML = samples.map(s =>
        `<button class="sec" onclick="screenSample('${s.id}')">${s.label}</button>`
      ).join('');
    }

    async function screenSample(sampleId) {
      setBusy(true, 'Running 143D forensic extraction, ResNet-18, Model 4, and U-Net...');
      const res = await fetch('/api/screen', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ sample_id: sampleId })
      });
      await handleScreenResponse(res);
    }

    document.getElementById('file-input').addEventListener('change', async (e) => {
      const file = e.target.files[0];
      if (!file) return;
      setBusy(true, `Screening ${file.name}...`);
      const reader = new FileReader();
      reader.onload = async () => {
        const b64 = reader.result.split(',')[1];
        const res = await fetch('/api/screen', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({ filename: file.name, image_base64: b64 })
        });
        await handleScreenResponse(res);
      };
      reader.readAsDataURL(file);
    });

    function setBusy(busy, msg) {
      document.getElementById('status-line').textContent = msg;
      document.querySelectorAll('button').forEach(b => b.disabled = busy);
    }

    async function handleScreenResponse(res) {
      const data = await res.json();
      setBusy(false, data.error ? `Error: ${data.error}` : `Screened ${data.filename} (${data.record_id}) successfully.`);
      if (data.error) return;

      currentId = data.record_id;
      document.getElementById('device-tag').textContent = `Compute: ${data.device}`;
      document.getElementById('results-panel').style.display = 'grid';
      document.getElementById('res-name').textContent = `${data.filename} (${data.record_id})`;
      document.getElementById('res-meta').textContent = `${data.dimensions} px · ${(data.size_bytes/1024).toFixed(1)} KB`;

      const v = document.getElementById('res-verdict');
      v.textContent = data.verdict;
      v.className = 'badge ' + (data.verdict === 'AUTHENTIC' ? 'auth' : 'tamp');

      document.getElementById('k-m2').textContent = data.model2_prob !== null ? (data.model2_prob * 100).toFixed(1) + '%' : 'N/A';
      document.getElementById('k-m2-sub').textContent = `Thresh ${(data.model2_thresh*100).toFixed(1)}% · ${data.model2_ms} ms`;

      document.getElementById('k-m3').textContent = data.model3_prob !== null ? (data.model3_prob * 100).toFixed(1) + '%' : 'N/A';

      document.getElementById('k-m4').textContent = data.model4_prob !== null ? (data.model4_prob * 100).toFixed(1) + '%' : 'N/A';
      document.getElementById('k-m4-sub').textContent = `Thresh ${(data.model4_thresh*100).toFixed(1)}% · ${data.model4_ms} ms`;

      document.getElementById('k-unet').textContent = data.unet_b64 ? `${data.unet_flagged_pct}% area` : 'N/A';
      document.getElementById('k-unet-sub').textContent = data.unet_b64 ? `256×256 mask · ${data.unet_ms} ms` : 'Weights not loaded';

      document.getElementById('res-sha').textContent = data.sha256;
      document.getElementById('vault-info').textContent = '';
      document.getElementById('crypto-log').textContent = '';

      document.getElementById('img-orig').src = data.original_b64;
      document.getElementById('img-ela').src = data.ela_b64;
      if (data.unet_b64) document.getElementById('img-unet').src = data.unet_b64;

      await refreshLedger();
    }

    async function lockVault() {
      if (!currentId) return;
      const res = await fetch('/api/vault/lock', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ record_id: currentId })
      });
      const data = await res.json();
      document.getElementById('crypto-log').textContent =
        `[AES-256-GCM LOCKED] 96-bit Nonce: ${data.nonce_hex} · Ciphertext: ${data.ciphertext_bytes} B · Round-trip verified: ${data.round_trip_verified}`;
      await refreshLedger();
    }

    async function tamperTest() {
      if (!currentId) return;
      const res = await fetch('/api/vault/tamper_test', {
        method: 'POST', headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({ record_id: currentId })
      });
      const data = await res.json();
      document.getElementById('crypto-log').textContent =
        `[1-BIT TAMPER TEST] SHA-256 Rejected Mutation: ${data.sha256_tamper_rejected} (${data.expected_sha256} != ${data.mutated_sha256}) · AES-GCM Auth Tag Rejected Bit-Flip: ${data.aes_gcm_tag_rejected}`;
    }

    async function refreshLedger() {
      const res = await fetch('/api/ledger');
      const rows = await res.json();
      document.getElementById('ledger-body').innerHTML = rows.map(r => `
        <tr>
          <td><code>${r.record_id}</code></td>
          <td>${r.filename}</td>
          <td>${r.model2_prob !== null ? (r.model2_prob*100).toFixed(1)+'%' : '-'}</td>
          <td>${r.model4_prob !== null ? (r.model4_prob*100).toFixed(1)+'%' : '-'}</td>
          <td><span class="badge ${r.verdict==='AUTHENTIC'?'auth':'tamp'}">${r.verdict}</span></td>
          <td><code>${r.sha256.slice(0,16)}...</code></td>
          <td>${r.vault_locked ? 'LOCKED ('+r.vault_nonce.slice(0,8)+'...)' : 'UNLOCKED'}</td>
          <td class="sub">${r.timestamp}</td>
        </tr>`).join('');
    }

    loadSamples();
  </script>
</body>
</html>
"""


def make_handler(registry: ModelRegistry):
    class PrototypeHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, payload: object) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/samples":
                self._send_json(HTTPStatus.OK, registry.list_samples())
            elif self.path == "/api/ledger":
                self._send_json(HTTPStatus.OK, registry.ledger)
            else:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                data = json.loads(raw.decode("utf-8"))
                if self.path == "/api/screen":
                    if "sample_id" in data:
                        samples = {s["id"]: s for s in registry.list_samples()}
                        s = samples.get(data["sample_id"])
                        if not s:
                            return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Unknown sample_id"})
                        p = Path(s["path"])
                        result = registry.screen_bytes(p.name, p.read_bytes())
                        return self._send_json(HTTPStatus.OK, result)
                    elif "image_base64" in data and "filename" in data:
                        img_bytes = base64.b64decode(data["image_base64"])
                        result = registry.screen_bytes(data["filename"], img_bytes)
                        return self._send_json(HTTPStatus.OK, result)
                    return self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Provide sample_id or image_base64"})
                elif self.path == "/api/vault/lock":
                    return self._send_json(HTTPStatus.OK, registry.lock_vault(data["record_id"]))
                elif self.path == "/api/vault/tamper_test":
                    return self._send_json(HTTPStatus.OK, registry.tamper_test(data["record_id"]))
                return self._send_json(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            except Exception as exc:
                return self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:
            return  # Keep console clean

    return PrototypeHandler


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Image Security & Protection Web Prototype.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    print("Loading AI models (Model 2, Model 3 ResNet-18, Model 4 Hybrid, U-Net)...")
    registry = ModelRegistry()
    server = ThreadingHTTPServer((args.host, args.port), make_handler(registry))
    print(f"Prototype running at http://{args.host}:{args.port} (Device: {registry.device})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down prototype server.")
        server.server_close()


if __name__ == "__main__":
    main()

