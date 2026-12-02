"""GraphVeil live demo: python -m graphveil.app <command>

Commands
  setup     download the MediaPipe face landmarker model + canonical face model (once)
  selftest  live camera view: landmarks, graph, head pose, blink and quality (stores nothing)
  calibrate one-time: learn which way left/right and up/down move on this camera
  enroll    consent -> quality -> random liveness challenges -> protected, encrypted template
  verify    same capture, then 1:1 match + explainable ACCEPT/REJECT/RETRY/STEP_UP decision
  revoke    delete the template and advance the revocation epoch
  history   security event history (no biometric data)
  status    where data lives, which models/keys exist

Privacy: camera frames stay in memory and are never written to disk. Only the protected
(BioHash) template is stored, encrypted with AES-256-GCM; keys live in a separate folder.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

from graphveil.app.audit import AuditLog
from graphveil.app.paths import MODEL_URLS, AppPaths, default_data_dir

WINDOW = "GraphVeil"
PRIVACY_NOTICE = """
GraphVeil research prototype - privacy notice
---------------------------------------------
* Purpose: voluntary 1:1 face verification for this demo app only. No search, no identification.
* Camera frames are processed in memory and never saved.
* Stored: a protected (cancelable) template derived from your facial landmark geometry,
  encrypted with AES-256-GCM. You can revoke it at any time (python -m graphveil.app revoke).
* This is an unreviewed research prototype - do not use it to protect anything important.
"""


# ----------------------------------------------------------------------------- setup
def cmd_setup(paths: AppPaths, force: bool = False) -> int:
    paths.models.mkdir(parents=True, exist_ok=True)
    for name, url in MODEL_URLS.items():
        dest = paths.model(name)
        if dest.exists() and not force:
            print(f"[ok] {name} already present ({dest.stat().st_size:,} bytes)")
            continue
        print(f"downloading {name}\n  from {url}")
        tmp = dest.with_suffix(dest.suffix + ".part")
        try:
            with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 16):
                    f.write(chunk)
        except Exception as exc:  # network errors are reported, not hidden
            print(f"[error] could not download {name}: {exc}")
            tmp.unlink(missing_ok=True)
            return 1
        tmp.replace(dest)
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        print(f"[ok] {name}: {dest.stat().st_size:,} bytes, sha256 {digest}")
    try:
        from graphveil.landmarks.canonical import load_obj_vertices

        v = load_obj_vertices(paths.model("canonical_face_model.obj"))
        print(f"[ok] canonical face model parsed: {v.shape[0]} vertices")
    except Exception as exc:
        print(f"[error] canonical model unreadable: {exc}")
        return 1
    print("Setup complete. Next: python -m graphveil.app selftest")
    return 0


# ----------------------------------------------------------------------------- runtime
class Runtime:
    def __init__(self, paths: AppPaths, args: argparse.Namespace, need_canonical: bool = True) -> None:
        from graphveil.landmarks.canonical import load_obj_vertices
        from graphveil.landmarks.mediapipe_adapter import MediaPipeFaceLandmarker
        from graphveil.landmarks.schemes import mediapipe_mesh_edges, mediapipe_scheme

        model = paths.model("face_landmarker.task")
        if not model.exists():
            raise SystemExit("Model missing. Run first:  python -m graphveil.app setup")
        self.scheme = mediapipe_scheme()
        self.edges = mediapipe_mesh_edges()
        canon = paths.model("canonical_face_model.obj")
        self.canonical = load_obj_vertices(canon) if canon.exists() else None
        if need_canonical and self.canonical is None:
            raise SystemExit("Canonical face model missing. Run:  python -m graphveil.app setup")
        self.landmarker = MediaPipeFaceLandmarker(model)
        self.args = args

    def embedder(self):  # type: ignore[no-untyped-def]
        from graphveil.biometrics.embedding import GeometryEmbedder

        return GeometryEmbedder(self.scheme, self.canonical)


def _session_config(args: argparse.Namespace):  # type: ignore[no-untyped-def]
    from graphveil.app.calibration import CameraCalibration
    from graphveil.liveness.challenge import ChallengeConfig
    from graphveil.liveness.session import SessionConfig

    cal = CameraCalibration.load(args.paths.camera_calibration)
    yaw = cal.yaw_sign * (-1.0 if args.flip_yaw else 1.0)
    pitch = cal.pitch_sign * (-1.0 if args.flip_pitch else 1.0)
    return SessionConfig(challenge=ChallengeConfig(yaw_sign=yaw, pitch_sign=pitch))


def _status_lines(view, rt: Runtime, frame) -> list[tuple[str, bool | None]]:  # type: ignore[no-untyped-def]
    lines: list[tuple[str, bool | None]] = []
    q = view.quality
    if q is not None:
        lines.append((f"quality: {q.message}", q.ok))
        m = q.metrics
        if "sharpness" in m:
            lines.append((f"sharpness {m['sharpness']:.0f}  light {m['brightness']:.0f}  "
                          f"eyes {m.get('interocular_px', 0):.0f}px", None))
    if frame is not None:
        from graphveil.liveness.headcues import head_cues

        turn, tilt = head_cues(frame.points, rt.scheme)
        lines.append((f"turn {turn:+.1f}  tilt {tilt:+.1f}", None))
    if frame is not None:
        from graphveil.liveness.blink import mean_ear

        lines.append((f"eye aspect ratio {mean_ear(frame.points, rt.scheme):.2f}", None))
    return lines


def run_capture(rt: Runtime, title: str):  # type: ignore[no-untyped-def]
    """Run one capture session with the live window. Returns (CaptureResult|None, timing dict)."""
    import cv2

    from graphveil.app.overlay import camera_panel, graph_panel
    from graphveil.capture.camera import Camera
    from graphveil.liveness.session import CaptureSession, Stage

    session = CaptureSession(rt.scheme, rt.canonical, _session_config(rt.args))
    emb = rt.embedder()
    times: list[float] = []
    diag = _Diagnostics(getattr(rt.args, "diagnostics", None))
    t_begin = time.perf_counter()
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    print(f"{title}: random challenge sequence = {[c.value for c in session.tracker.sequence]}")
    with Camera(rt.args.camera) as cam:
        for t, img in cam.frames():
            t0 = time.perf_counter()
            frame, n = rt.landmarker.detect(img, t)
            view = session.feed(t, frame, n, img)
            times.append(time.perf_counter() - t0)
            diag.row(t, view, frame, n, rt, session)
            aligned = emb.align(frame) if frame is not None else None
            left = camera_panel(img, rt.scheme.image_xy(frame.points) if frame is not None else None, None,
                                view.prompt, _status_lines(view, rt, frame), view.progress, view.stage.value)
            info = [f"|V| = {rt.scheme.n_graph} landmarks", f"|E| = {len(rt.edges)} mesh edges",
                    "embedding: 128-D geometry", f"frames captured: {len(session.identity)}",
                    f"{1000 * np.mean(times[-30:]):.0f} ms/frame"]
            right = graph_panel(aligned, rt.edges, left.shape[0], info)
            cv2.imshow(WINDOW, np.hstack([left, right]))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                print("cancelled by user")
                diag.close(session)
                cv2.destroyWindow(WINDOW)
                return None, {}
            if session.stage in (Stage.DONE, Stage.FAILED):
                break
    diag.close(session)
    timing = {"ms_per_frame_mean": 1000 * float(np.mean(times)), "ms_per_frame_std": 1000 * float(np.std(times)),
              "capture_seconds": time.perf_counter() - t_begin}
    return session.result(), timing


class _Diagnostics:
    """Optional per-frame numbers for calibration (--diagnostics FILE.csv).

    Writes scalar signals only (quality metrics, head cues, eye ratio, parallax residual,
    stage). Never images, landmarks, embeddings or templates.
    """

    COLS = ["t", "stage", "faces", "quality_ok", "brightness", "sharpness", "interocular_px",
            "turn", "tilt", "ear", "yaw3d", "pitch3d", "challenge", "progress", "parallax_residual", "prompt"]

    def __init__(self, path: str | None) -> None:
        self.f = None
        if path:
            import csv

            self.f = open(path, "w", newline="", encoding="utf-8")
            self.w = csv.writer(self.f)
            self.w.writerow(self.COLS)
            print(f"diagnostics: writing per-frame numbers (no images/landmarks) to {path}")

    def row(self, t, view, frame, n, rt, session) -> None:  # type: ignore[no-untyped-def]
        if self.f is None:
            return
        from graphveil.liveness.blink import mean_ear
        from graphveil.liveness.headcues import head_cues

        m = view.quality.metrics if view.quality else {}
        turn = tilt = ear = None
        if frame is not None:
            turn, tilt = head_cues(frame.points, rt.scheme)
            ear = mean_ear(frame.points, rt.scheme)
        cur = session.tracker.current
        res = session.parallax.residual()
        fmt = lambda v: "" if v is None else (f"{v:.4f}" if isinstance(v, float) else v)  # noqa: E731
        self.w.writerow([fmt(t), view.stage.value, n, int(bool(view.quality and view.quality.ok)),
                         fmt(m.get("brightness")), fmt(m.get("sharpness")), fmt(m.get("interocular_px")),
                         fmt(turn), fmt(tilt), fmt(ear),
                         fmt(view.pose.yaw if view.pose else None), fmt(view.pose.pitch if view.pose else None),
                         cur.value if cur else "", fmt(session.tracker.progress), fmt(res), view.prompt])

    def close(self, session) -> None:  # type: ignore[no-untyped-def]
        if self.f is not None:
            lv = session.result().liveness
            self.w.writerow([f"# summary: completed={lv.challenge_completed} blinks={lv.blinks_detected} "
                             f"parallax_residual={lv.parallax_residual} parallax_score={lv.parallax_score} "
                             f"failure={session.failure}"])
            self.f.close()
            self.f = None


def show_card(title: str, ok: bool | None, lines: list[str]) -> None:
    import cv2

    from graphveil.app.overlay import result_card

    print("\n" + title)
    for s in lines:
        print("  " + s)
    cv2.imshow(WINDOW, result_card(560, 900, title, ok, lines))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def _service(paths: AppPaths):  # type: ignore[no-untyped-def]
    from graphveil.biometrics import BioHashProtector, EnrollmentService, JsonFileRecordStore
    from graphveil.cryptography.keys import LocalFileKeyProvider

    keys = LocalFileKeyProvider(paths.keys)
    return EnrollmentService(BioHashProtector(dim=128, n_bits=64), keys, JsonFileRecordStore(paths.records)), keys


# ----------------------------------------------------------------------------- commands
def cmd_selftest(paths: AppPaths, args: argparse.Namespace) -> int:
    import cv2

    from graphveil.app.overlay import camera_panel, graph_panel
    from graphveil.capture.camera import Camera
    from graphveil.capture.quality import assess_quality
    from graphveil.liveness.blink import BlinkDetector, mean_ear
    from graphveil.liveness.headcues import head_cues
    from graphveil.liveness.parallax import ParallaxAnalyzer
    from graphveil.liveness.pose import HeadPoseEstimator

    rt = Runtime(paths, args, need_canonical=False)
    pose_est = HeadPoseEstimator(rt.canonical) if rt.canonical is not None else None
    blink, parallax = BlinkDetector(), ParallaxAnalyzer()
    print("Self-test: turn your head to YOUR LEFT - 'turn' should go UP (else use --flip-yaw).")
    print("Look UP - 'tilt' should go UP (else use --flip-pitch). Press q to quit. Nothing is stored.")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    with Camera(args.camera) as cam:
        for t, img in cam.frames():
            frame, n = rt.landmarker.detect(img, t)
            lines: list[tuple[str, bool | None]] = []
            aligned = None
            if frame is not None:
                if pose_est is None:
                    pose_est = HeadPoseEstimator(rt.scheme.object_space(frame.points))  # bootstrap reference
                pose = pose_est.estimate(rt.scheme.object_space(frame.points))
                q = assess_quality(frame, n, rt.scheme, pose, img)
                ear = mean_ear(frame.points, rt.scheme)
                blink.update(ear, t)
                turn, tilt = head_cues(frame.points, rt.scheme)
                parallax.update(turn, rt.scheme.image_xy(frame.points), rt.scheme.interocular(frame.points))
                res = parallax.residual()
                lines = [(f"quality: {q.message}", q.ok),
                         (f"turn {turn:+.1f}  tilt {tilt:+.1f}   (challenge needs about 8 / 5 from rest)", None),
                         (f"3D pose yaw {pose.yaw:+.0f}  pitch {pose.pitch:+.0f}  roll {pose.roll:+.0f}", None),
                         (f"EAR {ear:.2f}   blinks {len(blink.events)}", None),
                         (f"3D parallax residual {'turn your head' if res is None else f'{res:.3f} (photo ~0)'}", None)]
                if rt.canonical is not None:
                    aligned = rt.embedder().align(frame)
            left = camera_panel(img, rt.scheme.image_xy(frame.points) if frame is not None else None, None,
                                "Self-test (press q to quit)", lines, 0.0, "selftest")
            right = graph_panel(aligned, rt.edges, left.shape[0],
                                [f"|V|={rt.scheme.n_graph}", f"|E|={len(rt.edges)}"])
            cv2.imshow(WINDOW, np.hstack([left, right]))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
    cv2.destroyAllWindows()
    return 0


def cmd_calibrate(paths: AppPaths, args: argparse.Namespace, rt: "Runtime | None" = None) -> int:
    """Ask for two known movements and store which way the cues move on this camera."""
    import cv2

    from graphveil.app.calibration import CameraCalibration, movement_sign
    from graphveil.app.overlay import camera_panel
    from graphveil.capture.camera import Camera
    from graphveil.liveness.headcues import head_cues

    rt = rt or Runtime(paths, args, need_canonical=False)
    steps = [("turn", "<-- Turn your head to YOUR LEFT and hold", 0, 6.0),
             ("tilt", "^ Tilt your chin UP and hold", 1, 4.0)]
    signs: dict[str, float] = {}
    print("Camera calibration: follow the two prompts on screen (about 10 seconds).")
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    with Camera(args.camera) as cam:
        frames = cam.frames()
        for name, prompt, axis, min_change in steps:
            for attempt in range(3):
                rest: list[float] = []
                moved: list[float] = []
                t_start = None
                for t, img in frames:
                    t_start = t if t_start is None else t_start
                    phase_rest = t - t_start < 2.0
                    frame, n = rt.landmarker.detect(img, t)
                    if frame is not None and n == 1:
                        (rest if phase_rest else moved).append(head_cues(frame.points, rt.scheme)[axis])
                    text = "Look straight at the camera" if phase_rest else prompt
                    left = camera_panel(img, rt.scheme.image_xy(frame.points) if frame is not None else None,
                                        None, text, [(f"calibrating {name} ({attempt + 1}/3)", None)],
                                        min((t - t_start) / 5.0, 1.0), "calibrate")
                    cv2.imshow(WINDOW, left)
                    if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                        cv2.destroyAllWindows()
                        print("calibration cancelled")
                        return 1
                    if t - t_start > 5.0:
                        break
                sign = movement_sign(rest, moved, min_change)
                if sign is not None:
                    signs[name] = sign
                    break
                print(f"  {name}: movement too small, please try again")
            if name not in signs:
                cv2.destroyAllWindows()
                print(f"calibration failed: no clear {name} movement detected")
                return 1
    cv2.destroyAllWindows()
    cal = CameraCalibration(signs["turn"], signs["tilt"], True)
    cal.save(paths.camera_calibration)
    print(f"Calibration saved: left/right {'normal' if cal.yaw_sign > 0 else 'MIRRORED camera'}, "
          f"up/down {'normal' if cal.pitch_sign > 0 else 'reversed'}  ({paths.camera_calibration})")
    AuditLog(paths.audit).append("camera_calibrated", yaw_sign=cal.yaw_sign, pitch_sign=cal.pitch_sign)
    return 0


def _ensure_calibrated(paths: AppPaths, args: argparse.Namespace, rt: "Runtime") -> bool:
    from graphveil.app.calibration import CameraCalibration

    if CameraCalibration.load(paths.camera_calibration).calibrated:
        return True
    print("This camera has not been calibrated yet - running calibration first.")
    return cmd_calibrate(paths, args, rt) == 0


def cmd_enroll(paths: AppPaths, args: argparse.Namespace) -> int:
    from graphveil.authentication.decision import DecisionConfig, liveness_gate
    from graphveil.biometrics.enrollment import Consent
    from graphveil.graph.builder import build_graph
    from graphveil.landmarks.base import LandmarkFrame

    audit = AuditLog(paths.audit)
    svc, keys = _service(paths)
    already = svc.store.get(args.app, args.user) is not None
    if already and not args.replace:
        print(f"'{args.user}' is already enrolled. Use --replace to revoke and re-enroll.")
        return 1
    print(PRIVACY_NOTICE)
    if not args.yes and input("Type YES to consent to enrollment: ").strip().upper() != "YES":
        print("No consent given - nothing was captured or stored.")
        audit.append("enroll_declined", app=args.app, user=args.user)
        return 1
    if already:                      # only after consent: declining must not destroy the old enrollment
        svc.revoke(args.app, args.user)
        audit.append("revoked", app=args.app, user=args.user, reason="re-enrollment")
    consent = Consent(args.user, "graphveil-demo-v1", time.time())
    audit.append("consent_granted", app=args.app, user=args.user, policy=consent.policy_version)

    rt = Runtime(paths, args)
    if not _ensure_calibrated(paths, args, rt):
        return 1
    cap, timing = run_capture(rt, "Enrollment")
    if cap is None:
        audit.append("enroll_cancelled", app=args.app, user=args.user)
        return 1
    blocked = liveness_gate(cap, DecisionConfig())
    if blocked is not None:
        audit.append("enroll_refused", app=args.app, user=args.user, outcome=blocked.outcome.value,
                     reasons=blocked.reasons)
        show_card("ENROLLMENT REFUSED", False, blocked.reasons + [f"{k}: {v}" for k, v in blocked.signals.items()])
        return 2
    t0 = time.perf_counter()
    emb = rt.embedder()
    z = emb.embed(cap.identity_frames)
    meta = svc.enroll(args.app, args.user, z, consent)
    graph = build_graph(LandmarkFrame(emb.mean_shape(cap.identity_frames)), rt.edges, rt.canonical)
    enroll_ms = 1000 * (time.perf_counter() - t0)
    del z
    lv = cap.liveness
    audit.append("enrolled", app=args.app, user=args.user, record_id=meta.record_id, epoch=meta.btp_epoch,
                 protector=meta.protector, key_version=meta.key_version, challenges=lv.challenge_sequence)
    show_card("ENROLLED", True, [
        f"user: {args.user}   app: {args.app}",
        f"graph: {graph.num_nodes} nodes, {graph.num_undirected_edges} edges, {graph.x.shape[1]} node features",
        "embedding: 128-D (never stored)   protected template: BioHash 64 bits",
        f"encryption: AES-256-GCM, key v{meta.key_version}, record {meta.record_id[:8]}...",
        f"liveness: challenges {lv.challenge_sequence} passed, blinks {lv.blinks_detected}, "
        f"3D parallax {lv.parallax_score:.2f}",
        f"time: capture {timing['capture_seconds']:.1f}s, {timing['ms_per_frame_mean']:.0f} ms/frame, "
        f"enroll {enroll_ms:.0f} ms",
    ])
    return 0


def cmd_verify(paths: AppPaths, args: argparse.Namespace) -> int:
    from graphveil.authentication.decision import DecisionConfig, Outcome, decide, liveness_gate
    from graphveil.authentication.ratelimit import AttemptLimiter, LockedOutError
    from graphveil.biometrics.enrollment import ExpiredEnrollmentError, NotEnrolledError

    audit = AuditLog(paths.audit)
    svc, _ = _service(paths)
    limiter = AttemptLimiter(paths.attempts)
    try:
        limiter.check(args.app, args.user)
    except LockedOutError as exc:
        print(f"Locked: {exc}")
        audit.append("verify_blocked_lockout", app=args.app, user=args.user)
        return 3
    cfg = DecisionConfig(accept_threshold=args.threshold, step_up_threshold=args.threshold - 0.10)
    rt = Runtime(paths, args)
    if not _ensure_calibrated(paths, args, rt):
        return 1
    cap, timing = run_capture(rt, "Verification")
    if cap is None:
        return 1
    t0 = time.perf_counter()
    sim = None
    if liveness_gate(cap, cfg) is None:
        try:
            sim = svc.match(args.app, args.user, rt.embedder().embed(cap.identity_frames)).similarity
        except (NotEnrolledError, ExpiredEnrollmentError) as exc:
            print(f"{exc}")
    decision = decide(cap, sim, cfg)
    match_ms = 1000 * (time.perf_counter() - t0)
    # Lockout counts rejections AND failed liveness challenges (a photo cannot do the challenges,
    # so it must not get unlimited retries). Quality-only retries and STEP_UP neither count nor reset.
    challenge_failed = decision.outcome == Outcome.RETRY and any("challenge" in r for r in decision.reasons)
    if decision.outcome in (Outcome.ACCEPT, Outcome.REJECT) or challenge_failed:
        limiter.record(args.app, args.user, success=decision.outcome == Outcome.ACCEPT)
    audit.append("verify", app=args.app, user=args.user, outcome=decision.outcome.value,
                 reasons=decision.reasons, risk=decision.risk_score)
    ok = {Outcome.ACCEPT: True, Outcome.REJECT: False}.get(decision.outcome)
    show_card(decision.outcome.value, ok, [
        f"user: {args.user}   risk score: {decision.risk_score}/100",
        "reasons: " + ", ".join(decision.reasons),
        *[f"{k}: {v}" for k, v in decision.signals.items()],
        f"time: capture {timing['capture_seconds']:.1f}s, {timing['ms_per_frame_mean']:.0f} ms/frame, "
        f"match {match_ms:.0f} ms",
    ])
    return 0 if decision.outcome == Outcome.ACCEPT else 4


def cmd_revoke(paths: AppPaths, args: argparse.Namespace) -> int:
    svc, _ = _service(paths)
    epoch = svc.revoke(args.app, args.user)
    AuditLog(paths.audit).append("revoked", app=args.app, user=args.user, new_epoch=epoch)
    print(f"Revoked '{args.user}'. Any old template is now useless; re-enroll to use the app again.")
    return 0


def cmd_history(paths: AppPaths, args: argparse.Namespace) -> int:
    log = AuditLog(paths.audit)
    entries = log.entries()
    for e in entries[-args.last:]:
        extra = {k: v for k, v in e.items() if k not in ("time", "event", "hash", "prev")}
        print(f"{e['time']}  {e['event']:<24} {extra}")
    print(f"\n{len(entries)} events; tamper-evident chain intact: {log.verify_chain()}")
    return 0


def cmd_status(paths: AppPaths, args: argparse.Namespace) -> int:
    print(f"data folder : {paths.root}")
    for name in MODEL_URLS:
        p = paths.model(name)
        print(f"model       : {name}: {'present' if p.exists() else 'MISSING (run setup)'}")
    print(f"keys folder : {paths.keys} (dev key store - keep private)")
    print(f"records     : {paths.records}")
    print(f"audit log   : {paths.audit}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m graphveil.app", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", type=Path, default=None, help="default: %%LOCALAPPDATA%%\\GraphVeil")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--force", action="store_true")
    for name in ("selftest", "calibrate", "enroll", "verify"):
        c = sub.add_parser(name)
        c.add_argument("--camera", type=int, default=0)
        c.add_argument("--flip-yaw", action="store_true", help="if left/right challenges are reversed")
        c.add_argument("--flip-pitch", action="store_true", help="if up/down challenges are reversed")
        if name in ("enroll", "verify"):
            c.add_argument("--diagnostics", metavar="FILE.csv", default=None,
                           help="write per-frame calibration numbers (no images/landmarks)")
            c.add_argument("--user", required=True)
            c.add_argument("--app", default="graphveil-demo")
    enr = sub.choices["enroll"]
    enr.add_argument("--replace", action="store_true")
    enr.add_argument("--yes", action="store_true", help="skip the typed consent prompt")
    sub.choices["verify"].add_argument("--threshold", type=float, default=0.80)
    r = sub.add_parser("revoke")
    r.add_argument("--user", required=True)
    r.add_argument("--app", default="graphveil-demo")
    h = sub.add_parser("history")
    h.add_argument("--last", type=int, default=30)
    sub.add_parser("status")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    paths = AppPaths(args.data_dir or default_data_dir())
    paths.root.mkdir(parents=True, exist_ok=True)
    args.paths = paths
    handlers = {"setup": lambda: cmd_setup(paths, args.force), "selftest": lambda: cmd_selftest(paths, args),
                "calibrate": lambda: cmd_calibrate(paths, args),
                "enroll": lambda: cmd_enroll(paths, args), "verify": lambda: cmd_verify(paths, args),
                "revoke": lambda: cmd_revoke(paths, args), "history": lambda: cmd_history(paths, args),
                "status": lambda: cmd_status(paths, args)}
    return handlers[args.cmd]()


if __name__ == "__main__":
    sys.exit(main())
