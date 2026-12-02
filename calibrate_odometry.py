"""Wheel-odometry calibration for the Thymio from logged wheel speeds + camera poses.

Fits three parameters by least squares:
    kl, kr        : mm/s of wheel travel per raw speed unit, left / right
    wheelbase_mm  : distance between the wheels

Method: the log is cut into windows of ~1 s between camera frames. For each
window, the odometry model is integrated from the wheel speeds, starting at
the pose of the first camera frame, and the predicted *relative* motion
(dx, dy, dtheta in the start frame) is compared with the camera's relative
motion. Relative motion is used so the absolute camera frame does not matter.

INPUT FILES (CSV with a header row)
    odom.csv : t, ul, ur            wheel speeds in RAW units (e.g. motor.left.speed)
    cam.csv  : t, x, y, theta       camera pose, mm and radians (see --degrees)
  Times are seconds on ONE shared clock (see --cam-delay if the camera lags).

HOW TO RECORD THE DATA (this decides whether the fit works)
  The three parameters are only separable if the log contains BOTH:
    - straight driving, forward and backward (sets the mean scale, and the
      left/right difference through the heading drift), and
    - spins in place, clockwise and counter-clockwise (sets the wheelbase).
  Also include a few arcs and use the speeds you will actually drive at.
  Keep the marker visible; 3-5 minutes of motion is plenty.

USAGE
    python calibrate_odometry.py odom.csv cam.csv --out calib.json
    python calibrate_odometry.py --selftest
"""
import argparse
import json
import math
import sys

import numpy as np
from scipy.optimize import least_squares


def wrap(a):
    return np.arctan2(np.sin(a), np.cos(a))


# --------------------------------------------------------------------------
# Odometry model
# --------------------------------------------------------------------------
def relative_motion(params, w):
    """Integrate one window; return (dx, dy, dtheta) in the window's start frame."""
    kl, kr, L = params
    vl, vr = kl * w["ul"], kr * w["ur"]
    v = 0.5 * (vl + vr)
    om = (vr - vl) / L
    dth = om * w["dt"]
    th_end = np.cumsum(dth)
    th_mid = th_end - 0.5 * dth
    dx = float(np.sum(v * w["dt"] * np.cos(th_mid)))
    dy = float(np.sum(v * w["dt"] * np.sin(th_mid)))
    return dx, dy, float(th_end[-1])


# --------------------------------------------------------------------------
# Windows
# --------------------------------------------------------------------------
def build_windows(odom, cam, window_s=1.0, max_gap_s=0.5, cam_delay=0.0):
    """odom: dict t, ul, ur.  cam: dict t, x, y, th.  Returns a list of windows."""
    ot = odom["t"]
    med_dt = float(np.median(np.diff(ot)))
    windows, i, n = [], 0, len(cam["t"])
    while i < n - 1:
        j = i + 1
        while j < n and cam["t"][j] - cam["t"][i] < window_s:
            j += 1
        if j >= n:
            break
        # Skip windows where the camera had a gap (frames dropped for too long).
        if cam["t"][j] - cam["t"][i] > window_s + max_gap_s:
            i = j
            continue
        ta, tb = cam["t"][i] + cam_delay, cam["t"][j] + cam_delay
        ok = ta >= ot[0] and tb <= ot[-1] + med_dt
        if ok:
            inner = ot[(ot > ta) & (ot < tb)]
            pts = np.concatenate(([ta], inner, [tb]))
            idx = np.searchsorted(ot, pts[:-1], side="right") - 1
            dt = np.diff(pts)
            if dt.max() <= max_gap_s and idx.min() >= 0:
                idx = np.minimum(idx, len(ot) - 1)
                th0 = cam["th"][i]
                dp = np.array([cam["x"][j] - cam["x"][i], cam["y"][j] - cam["y"][i]])
                c, s = math.cos(th0), math.sin(th0)
                windows.append({
                    "dt": dt, "ul": odom["ul"][idx], "ur": odom["ur"][idx],
                    "cam": np.array([c * dp[0] + s * dp[1],      # rotate into start frame
                                     -s * dp[0] + c * dp[1],
                                     float(wrap(cam["th"][j] - th0))]),
                })
        i = j
    return windows


# --------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------
def fit(windows, x0=(0.4, 0.4, 94.0), sigma_pos=3.0, sigma_theta=0.02):
    sp, st = math.sqrt(2) * sigma_pos, math.sqrt(2) * sigma_theta

    def residuals(p):
        out = np.empty(3 * len(windows))
        for k, w in enumerate(windows):
            dx, dy, dth = relative_motion(p, w)
            out[3 * k] = (dx - w["cam"][0]) / sp
            out[3 * k + 1] = (dy - w["cam"][1]) / sp
            out[3 * k + 2] = float(wrap(dth - w["cam"][2])) / st
        return out

    r0 = residuals(np.array(x0, float))
    sol = least_squares(residuals, x0, loss="soft_l1", f_scale=2.0,
                        x_scale=[0.1, 0.1, 10.0],
                        bounds=([0.05, 0.05, 30.0], [5.0, 5.0, 300.0]))
    r = residuals(sol.x)
    n = len(sol.x)
    # Windows with any residual beyond 3 sigma are treated as outliers
    # (bad camera frames, slips). Statistics use the inlier windows only.
    inl = np.all(np.abs(r.reshape(-1, 3)) < 3.0, axis=1)
    J = sol.jac.reshape(-1, 3, n)[inl].reshape(-1, n)
    r_in = r.reshape(-1, 3)[inl].ravel()
    s2 = float(np.sum(r_in ** 2) / max(len(r_in) - n, 1))
    try:
        cov = np.linalg.inv(J.T @ J) * max(1.0, s2)
        se = np.sqrt(np.diag(cov))
    except np.linalg.LinAlgError:
        se = np.full(n, np.nan)
    return sol.x, se, r0, r, (sp, st), inl


def report(p, se, r0, r, sig, n_windows, inl):
    sp, st = sig

    def rms(res):
        a = res.reshape(-1, 3)[inl]
        pos = np.sqrt(np.mean((a[:, :2] * sp) ** 2))
        ang = np.degrees(np.sqrt(np.mean((a[:, 2] * st) ** 2)))
        return pos, ang

    b, a = rms(r0), rms(r)
    names = ["kl (mm/s per unit)", "kr (mm/s per unit)", "wheelbase (mm)"]
    print(f"windows used: {n_windows}")
    for nm, v, e in zip(names, p, se):
        print(f"  {nm:22s} {v:9.4f}  +/- {e:.4f}")
    print(f"  residual per window (inliers)  before: {b[0]:.1f} mm, {b[1]:.2f} deg"
          f"   after: {a[0]:.1f} mm, {a[1]:.2f} deg")
    bad = float(np.mean(~inl))
    print(f"  windows treated as outliers (>3 sigma after fit): {100 * bad:.1f}%")
    warn = False
    for nm, v, e in zip(names, p, se):
        if not np.isfinite(e) or e / v > 0.05:
            print(f"  WARNING: {nm} is poorly determined (SE > 5%). "
                  "The log probably lacks straight runs or spins in place.")
            warn = True
    if a[0] > 2 * b[0] or bad > 0.15:
        print("  WARNING: the fit is poor. Check units, the camera frame/angle "
              "sign, --cam-delay, and that angles are in radians.")
        warn = True
    return warn


class WheelCalibration:
    """Load the saved result and convert raw wheel speeds to mm/s."""

    def __init__(self, kl, kr, wheelbase_mm):
        self.kl, self.kr, self.wheelbase_mm = kl, kr, wheelbase_mm

    @classmethod
    def load(cls, path):
        d = json.load(open(path))
        return cls(d["kl"], d["kr"], d["wheelbase_mm"])

    def speeds_mm_s(self, ul, ur):
        return self.kl * ul, self.kr * ur


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def load_csv(path, cols):
    d = np.genfromtxt(path, delimiter=",", names=True)
    missing = [c for c in cols if c not in d.dtype.names]
    if missing:
        sys.exit(f"{path}: missing columns {missing}; found {list(d.dtype.names)}")
    return {c: np.asarray(d[c], float) for c in cols}


# --------------------------------------------------------------------------
# Self-test on simulated data with known parameters
# --------------------------------------------------------------------------
def simulate(truth, seed=0):
    rng = np.random.default_rng(seed)
    kl, kr, L = truth
    sched = [(3, 150, 150), (2, 120, -120), (3, 150, 150), (2, -120, 120),
             (3, -150, -150), (4, 200, 100), (4, 100, 200), (3, 180, 180),
             (2, 100, -100), (2, -100, 100)] * 4
    dt = 0.01
    pose = np.array([0.0, 0.0, 0.3])
    ot, ul, ur, ct, cx, cy, cth = [], [], [], [], [], [], []
    step = 0
    for dur, a, b in sched:
        for _ in range(int(dur / dt)):
            v = 0.5 * (kl * a + kr * b)
            om = (kr * b - kl * a) / L
            thm = pose[2] + 0.5 * om * dt
            pose += [v * dt * math.cos(thm), v * dt * math.sin(thm), om * dt]
            step += 1
            t = step * dt
            if step % 2 == 0:                       # 50 Hz wheel-speed log
                ot.append(t); ul.append(a + rng.normal(0, 3)); ur.append(b + rng.normal(0, 3))
            if step % 10 == 0 and rng.random() > 0.15:   # 10 Hz camera, 15% dropped
                z = pose + rng.normal(0, 1, 3) * [3.0, 3.0, 0.02]
                if rng.random() < 0.02:             # outlier frame
                    z += [rng.normal(0, 60), rng.normal(0, 60), rng.normal(0, 0.8)]
                ct.append(t); cx.append(z[0]); cy.append(z[1]); cth.append(z[2])
    odom = {"t": np.array(ot), "ul": np.array(ul), "ur": np.array(ur)}
    cam = {"t": np.array(ct), "x": np.array(cx), "y": np.array(cy), "th": np.array(cth)}
    return odom, cam


def selftest():
    truth = (0.43, 0.39, 97.0)
    odom, cam = simulate(truth)
    wins = build_windows(odom, cam)
    p, se, r0, r, sig, inl = fit(wins)
    print(f"truth:  kl={truth[0]}  kr={truth[1]}  wheelbase={truth[2]}")
    report(p, se, r0, r, sig, len(wins), inl)
    err = np.abs(p - truth) / truth
    ok = bool(np.all(err < 0.01))
    print(f"relative error: {np.round(100 * err, 2)} %   ->   {'PASS' if ok else 'FAIL'} (< 1%)")
    return 0 if ok else 1


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("odom", nargs="?")
    ap.add_argument("cam", nargs="?")
    ap.add_argument("--out", default="calib.json")
    ap.add_argument("--window", type=float, default=1.0, help="window length in s (default 1.0)")
    ap.add_argument("--cam-delay", type=float, default=0.0,
                    help="camera latency in s: a frame stamped t was captured at t - delay "
                         "(so pass the positive latency; default 0)")
    ap.add_argument("--degrees", action="store_true", help="camera theta is in degrees")
    ap.add_argument("--sigma-pos", type=float, default=3.0, help="camera position noise, mm")
    ap.add_argument("--sigma-theta", type=float, default=0.02, help="camera heading noise, rad")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        sys.exit(selftest())
    if not (a.odom and a.cam):
        ap.error("give odom.csv and cam.csv, or --selftest")

    odom = load_csv(a.odom, ["t", "ul", "ur"])
    c = load_csv(a.cam, ["t", "x", "y", "theta"])
    cam = {"t": c["t"], "x": c["x"], "y": c["y"],
           "th": np.radians(c["theta"]) if a.degrees else c["theta"]}
    # A frame stamped t was captured at t - delay; shift into odometry time.
    wins = build_windows(odom, cam, a.window, cam_delay=-a.cam_delay)
    if len(wins) < 20:
        sys.exit(f"only {len(wins)} usable windows; need more data or check the timestamps")
    p, se, r0, r, sig, inl = fit(wins, sigma_pos=a.sigma_pos, sigma_theta=a.sigma_theta)
    report(p, se, r0, r, sig, len(wins), inl)
    json.dump({"kl": p[0], "kr": p[1], "wheelbase_mm": p[2],
               "units_per_mm_s": 1.0 / (0.5 * (p[0] + p[1])),
               "se": list(se)}, open(a.out, "w"), indent=2)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
