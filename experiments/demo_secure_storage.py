"""Interactive check of what GraphVeil v0.1 actually does today.

Run:  python experiments/demo_secure_storage.py

Uses SYNTHETIC face landmarks (no camera; webcam capture, spoof detection and liveness are
not implemented yet - see docs/roadmap.md phases 3 and 6). Writes an encrypted record to
./demo_store/ so you can open the file and see that it is ciphertext. Delete demo_store/ after.
"""

from __future__ import annotations

import base64
import dataclasses
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from graphveil.biometrics import BioHashProtector, Consent, EnrollmentService, JsonFileRecordStore  # noqa: E402
from graphveil.biometrics.enrollment import NotEnrolledError  # noqa: E402
from graphveil.cryptography import InMemoryKeyProvider, RecordIntegrityError  # noqa: E402
from graphveil.graph import anatomical_68_edges, build_graph  # noqa: E402
from graphveil.landmarks import SyntheticFaceGenerator, reference_shape_68  # noqa: E402


def step(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    store_dir = Path("demo_store")
    gen, ref, edges = SyntheticFaceGenerator(dim=3), reference_shape_68(), anatomical_68_edges()
    rng = np.random.default_rng(7)

    # Embedding: here a fixed random projection of the normalised graph geometry (the trained
    # GNN is phase 5). Good enough to demonstrate storage/matching mechanics, not accuracy.
    # Use each face's deviation from the average face: the shared mean shape carries no identity.
    from graphveil.graph.normalize import center_and_scale

    ref_n = center_and_scale(ref)[0]
    proj = np.random.default_rng(0).normal(size=(68 * 3, 128))

    def embed(identity_id: int):
        g = build_graph(gen.random_capture(gen.identity(identity_id), rng, noise=0.005), edges, ref)
        z = (g.positions - ref_n).ravel() @ proj
        return z / np.linalg.norm(z), g

    keys = InMemoryKeyProvider()
    svc = EnrollmentService(BioHashProtector(dim=128, n_bits=64), keys, JsonFileRecordStore(store_dir))

    step("1. Capture (synthetic) and build the facial graph")
    z_alice, g = embed(1)
    print(f"graph: {g.num_nodes} landmarks, {g.num_undirected_edges} edges, 128-D embedding")

    step("2. Enroll with consent -> protected template, AES-256-GCM encrypted on disk")
    meta = svc.enroll("demo-app", "alice", z_alice, Consent("alice", "policy-v1", time.time()))
    path = store_dir / "demo-app" / "alice.record.json"
    print(f"record written: {path.resolve()}")
    print("file content (open it yourself - the template is unreadable ciphertext):")
    print("  " + path.read_text(encoding="utf-8")[:300] + " ...")
    print("raw embedding stored anywhere?", "NO (only the encrypted protected template)")

    step("3. Verify: same person vs different person")
    genuine = svc.match("demo-app", "alice", embed(1)[0]).similarity
    impostor = svc.match("demo-app", "alice", embed(2)[0]).similarity
    print(f"alice again : similarity {genuine:.2f}")
    print(f"someone else: similarity {impostor:.2f}   (chance level is 0.50)")

    step("4. Tamper with the stored file -> must be rejected")
    rec = svc.store.get("demo-app", "alice")
    raw = bytearray(base64.b64decode(rec.ciphertext_b64))
    raw[0] ^= 1
    for label, bad in [
        ("one bit of ciphertext flipped", dataclasses.replace(rec, ciphertext_b64=base64.b64encode(bytes(raw)).decode())),
        ("record relabelled as user 'mallory'", dataclasses.replace(rec, metadata=dataclasses.replace(rec.metadata, user_id="mallory"))),
        ("expiry date extended", dataclasses.replace(rec, metadata=dataclasses.replace(rec.metadata, expires_at=9e12))),
    ]:
        try:
            svc.cipher.open(bad)
            print(f"[FAIL] {label}: accepted!")
        except RecordIntegrityError:
            print(f"[OK]   {label}: rejected")

    step("5. Wrong key (e.g. stolen database without the key)")
    try:
        EnrollmentService(svc.protector, InMemoryKeyProvider(), svc.store).match("demo-app", "alice", z_alice)
        print("[FAIL] decrypted with a different key!")
    except RecordIntegrityError:
        print("[OK]   cannot decrypt without the right key")

    step("6. Revoke and re-enroll")
    old_template = svc.protector.from_bytes(svc.cipher.open(rec))
    svc.revoke("demo-app", "alice")
    try:
        svc.match("demo-app", "alice", z_alice)
    except NotEnrolledError:
        print("[OK]   after revocation, alice cannot authenticate")
    svc.enroll("demo-app", "alice", z_alice, Consent("alice", "policy-v1", time.time()))
    new_template = svc.protector.from_bytes(svc.cipher.open(svc.store.get("demo-app", "alice")))
    print(f"old vs new template similarity: {svc.protector.compare(old_template, new_template):.2f} "
          "(~0.50 = unrelated, so a leaked old template is useless)")

    step("NOT YET IMPLEMENTED")
    print("- webcam face capture and quality checks  (phase 3)")
    print("- spoof / presentation-attack detection   (phase 6)")
    print("- liveness challenges (turn head, blink)  (phase 6)")
    print(f"\nDone. Record id {meta.record_id}. Delete the '{store_dir}' folder when finished.")


if __name__ == "__main__":
    main()
