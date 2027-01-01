"""Metric board pose from undistorted SDK depth rays, independently checked against held-out depth."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation


def solve_board_pose(payload, board_fit, optical_fit, board_check, *, max_rms_mm, max_error_mm):
    if np.max(np.abs(board_fit[:, 2])) > 1e-8:
        raise ValueError("planar_pnp fit IDs must all lie on the AprilGrid print plane Z=0")
    focal = payload.get("sdk_depth_focal_pixels")
    if (not isinstance(focal, list) or len(focal) != 2 or
            not all(type(x) in (float, int) and np.isfinite(x) and x > 0 for x in focal)):
        raise ValueError("Expected SDK depth focal lengths in pixels")

    def observed(split):
        values = [p.get("normalized_ray_xy") for p in payload["points"] if p["split"] == split]
        if any(not isinstance(v, list) or len(v) != 2 or not all(type(x) in (float,int) for x in v) for v in values):
            raise ValueError("A calibrated normalized optical ray is required for each selected tag")
        rays = np.asarray(values, dtype=np.float64)
        if not np.isfinite(rays).all():
            raise ValueError("Non-finite normalized optical ray")
        return rays

    fit_rays, check_rays = observed("fit"), observed("validation")
    spread = np.linalg.svd((fit_rays - fit_rays.mean(axis=0)) * focal, compute_uv=False) / np.sqrt(len(fit_rays))
    if spread[1] < 10. or spread[1] < .05 * spread[0]:
        raise ValueError("The observed planar fit tags occupy a narrow/degenerate image region")
    center = board_fit.mean(axis=0)
    # This local plane frame faces the camera's positive optical Z for a top-down view.
    basis = np.diag([1., -1., -1.])
    plane = np.ascontiguousarray((board_fit - center) @ basis)
    camera_matrix = np.eye(3, dtype=np.float64)
    success, rotations, translations, _ = cv2.solvePnPGeneric(
        plane, fit_rays, camera_matrix, None, flags=cv2.SOLVEPNP_IPPE)
    if not success:
        raise ValueError("IPPE did not return a board pose")
    candidates = []
    for rvec, tvec in zip(rotations, translations):
        if not np.isfinite(rvec).all() or not np.isfinite(tvec).all():
            continue
        rvec, tvec = cv2.solvePnPRefineLM(plane, fit_rays, camera_matrix, None, rvec.copy(), tvec.copy())
        rcam = cv2.Rodrigues(rvec)[0] @ basis
        tcam = tvec.ravel() - rcam @ center
        if not np.isfinite(rcam).all() or not np.isfinite(tcam).all():
            continue
        predicted = board_fit @ rcam.T + tcam
        camera_position = -rcam.T @ tcam
        view = camera_position - center
        if np.any(predicted[:, 2] <= .01) or view[2] <= .10 * np.linalg.norm(view):
            continue
        fit_pixels = np.linalg.norm((predicted[:, :2] / predicted[:, 2:] - fit_rays) * focal, axis=1)
        fit_errors = np.linalg.norm(predicted - optical_fit, axis=1) * 1000.
        rms_px, rms_mm = float(np.sqrt(np.mean(fit_pixels**2))), float(np.sqrt(np.mean(fit_errors**2)))
        if rms_px > 1.5 or np.max(fit_pixels) > 3. or rms_mm > max_rms_mm or np.max(fit_errors) > max_error_mm:
            continue
        candidates.append((rms_px, rms_mm, rcam, tcam, camera_position))
    if not candidates:
        raise ValueError("No front-facing planar fit agrees with both image rays and measured fit depths")
    candidates.sort(key=lambda c: c[0] + c[1] / max_rms_mm)
    rms_px, rms_mm, rcam, tcam, camera_position = candidates[0]
    for other_px, other_mm, other_rotation, _, other_position in candidates[1:]:
        angular_difference = Rotation.from_matrix(other_rotation @ rcam.T).magnitude()
        materially_different = np.linalg.norm(camera_position - other_position) > .002 or angular_difference > np.deg2rad(.3)
        if materially_different and abs(other_px-rms_px) < .4 and abs(other_mm-rms_mm) < 1.5:
            raise ValueError("Two materially different planar poses remain plausible; recapture at a more oblique angle")
    check = board_check @ rcam.T + tcam
    if np.any(check[:, 2] <= .01):
        raise ValueError("Predicted validation points lie behind the optical frame")
    check_pixels = np.linalg.norm((check[:, :2]/check[:, 2:] - check_rays) * focal, axis=1)
    check_rms = float(np.sqrt(np.mean(check_pixels**2)))
    if check_rms > 1.5 or np.max(check_pixels) > 3.:
        raise ValueError("Held-out ray reprojection exceeds 1.5 px RMS or 3 px maximum")
    meta = {"image_residual_units": "equivalent depth pixels from normalized rays times SDK focal lengths",
            "fit_reprojection_rms_px": rms_px, "validation_reprojection_rms_px": check_rms,
            "validation_reprojection_max_px": float(np.max(check_pixels)), "fit_image_rms_spread_px": spread.tolist(),
            "validation_scope": ("includes independently observed elevated check targets" if np.any(np.abs(board_check[:, 2]) > .005)
                                 else "print plane only; separately test the working heights with physical targets")}
    return rcam.T, camera_position, meta
