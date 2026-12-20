# Roadmap and Known Limitations

This page records what is finished, what is weak, and what would move the work
forward. It is deliberately blunt; the limitations are part of the result.

## Working today

- Classical forensic pipeline over 143 features with scene-grouped splits,
  validation-only thresholds, bootstrap CIs, and a robustness sweep.
- Three classical candidates compared; HistGBDT selected on validation AUC.
- Fine-tuned ResNet-18 and a 655-D hybrid detector as separate arms.
- U-Net pixel-level localisation with honest Dice/IoU reporting.
- SHA-256 and AES-256-GCM protection checks with a committed audit record.
- CLI screener and a standard-library web prototype.
- 79 unit tests covering metrics, cache, leakage, feature liveness, and artifact
  hygiene.

## Known limitations

- **CASIA format confound.** Authentic and tampered files differ in container,
  inflating in-domain accuracy. The format-normalised run is the fairer number.
- **Zero-shot transfer is at chance** on COVERAGE and Columbia. The model learns
  corpus-specific evidence, not universal forgery cues.
- **F1 collapses under recompression** because the threshold is frozen from
  clean validation. ROC-AUC and PR-AUC are the threshold-free comparisons.
- **Localisation is weak.** U-Net Dice 0.286 and false-positive area 0.328 on
  authentic images; tile rescoring is worse.
- **Copy-move is thin.** Only 101 test images, so claims are limited.
- **Single seed** for the main classical run; the multiseed summary repeats one
  hybrid configuration rather than sampling training variance.
- **Feature groups can die silently** if not asserted; the copy-move group was
  zero for most of the project's history before the liveness test was added.
- **Protection is a demonstration.** Fixed demo key, no rotation, no access
  control; hashing proves equality, not authenticity.

## Next work

1. **Cross-corpus training.** Mix corpora or apply domain generalisation so the
   detector does not collapse on a new camera or container.
2. **Threshold calibration under degradation.** Choose thresholds that survive
   recompression instead of freezing a clean-validation cut-off.
3. **Better localisation.** Dice/BCE loss, hard-negative authentic crops, and
   evaluation at the image-level operating point.
4. **Multi-seed variance** for every arm, reported with intervals.
5. **Provenance.** Evaluate C2PA-style signing alongside hashing so origin, not
   only integrity, is addressed.
6. **Larger copy-move evaluation** before making any copy-move claim.
7. **Deployment hardening** if the prototype is ever exposed beyond localhost:
   auth, TLS, rate limiting, and real key management.
