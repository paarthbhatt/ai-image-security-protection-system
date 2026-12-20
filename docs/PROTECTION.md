# Integrity Protection

The "protection" half of the project demonstrates byte-level integrity and
authenticated storage. It does not make an image authentic; it proves that a
file is the same file a trusted party recorded earlier.

## SHA-256 hashing

`protection.sha256_file` streams the file in 1 MiB chunks and returns the hex
digest. `verify_hash` recomputes it and compares. Any single-byte change
produces a different digest, so a stored reference hash catches accidental or
deliberate modification.

The reference hash must be created **before** distribution and stored somewhere
the attacker does not control. A hash shipped alongside the image proves
nothing.

## AES-256-GCM

`encrypt_bytes` and `decrypt_bytes` wrap `cryptography`'s `AESGCM`:

- 256-bit key derived for the demo as `sha256(b"presentation-demo-key-not-a-secret")`;
- a fresh 12-byte nonce per encryption, returned separately;
- authenticated encryption, so a modified ciphertext fails to decrypt rather
  than returning corrupted plaintext.

The demo key is deliberately public and is **not** a secret-management pattern.
Real deployments need a KMS or OS keychain and a key-rotation policy.

## Protection checks

`protection.run_protection_checks(sample_path, output_dir, root)`:

1. computes the SHA-256 of the sample;
2. writes a copy with one byte flipped at the midpoint;
3. verifies the original still matches and the mutated copy does not;
4. runs an AES-GCM encrypt/decrypt round trip;
5. flips a ciphertext byte and confirms decryption is rejected;
6. writes `audit_record.json` with the result and a UTC timestamp.

Paths in the audit record are made relative to the repository root so a
committed record neither leaks a home directory nor breaks on another checkout.

## Audit record

```json
{
  "sample_file": "data/.../sample.jpg",
  "sha256": "…",
  "reference_hash_matches": true,
  "mutated_file_rejected": true,
  "aes_gcm_round_trip": true,
  "aes_gcm_modified_ciphertext_rejected": true,
  "encryption_error": null,
  "checked_at_utc": "…"
}
```

## Limits

- Hashing detects change, not origin. It says nothing about who created the
  image or whether its content is truthful.
- GCM authenticates ciphertext, not the plaintext's meaning.
- The prototype keeps keys in memory and does not implement rotation, access
  control, or secure deletion.
- Watermarking and provenance signing (for example C2PA) are out of scope here.
