"""Convention-free head-movement cues from 2D landmarks, used to judge the active challenges.

Measured in % of the inter-ocular distance, in a frame aligned with the eye line (so head roll
does not leak in):

  turn  = horizontal offset of the nose tip from the eye-centre midpoint
          (+ when the nose moves toward image-right of the *unmirrored* camera image,
           i.e. the person turns toward THEIR LEFT)
  tilt  = vertical offset of the nose tip from the eye-centre midpoint, y up
          (increases when the person looks UP: the protruding nose tip rises toward the eyes)

Unlike Euler angles from a 3D fit, these do not depend on the orientation convention of a
reference model, so the direction of "left" and "up" cannot silently flip.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from graphveil.landmarks.schemes import LandmarkScheme


def head_cues(points: NDArray[np.float64], scheme: LandmarkScheme) -> tuple[float, float]:
    """Return (turn, tilt) in percent of inter-ocular distance."""
    obj = scheme.object_space(np.asarray(points, dtype=np.float64))[:, :2]   # x right, y up
    le_o, le_i = obj[scheme.left_eye[0]], obj[scheme.left_eye[3]]
    re_o, re_i = obj[scheme.right_eye[0]], obj[scheme.right_eye[3]]
    mid = (le_o + le_i + re_o + re_i) / 4.0
    axis = obj[scheme.right_eye_outer] - obj[scheme.left_eye_outer]
    iod = float(np.linalg.norm(axis))
    if iod < 1e-9:
        return 0.0, 0.0
    ex = axis / iod
    if ex[0] < 0:                       # keep the eye axis pointing to +x
        ex = -ex
    ey = np.array([-ex[1], ex[0]])      # perpendicular, pointing up
    d = obj[scheme.nose_tip] - mid
    return float(100.0 * d @ ex / iod), float(100.0 * d @ ey / iod)
