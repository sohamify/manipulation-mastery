"""
Module 2 lab — trajectory generation (Step 2 maths, sections 2–6).
Fill in each TODO (the lab doc walks you through them). NumPy only.
Run:  python3 -m pytest test_trajectory.py -v
"""
import numpy as np

QUINTIC_VPEAK = 15.0 / 8.0             # peak velocity  = 1.875 * delta / T
QUINTIC_APEAK = 10.0 / np.sqrt(3.0)    # peak accel     = 5.774 * delta / T^2


# ---------------------------------------------------------------------------
# 1. Quintic coefficients via the 6x6 boundary-condition system (§3)
# ---------------------------------------------------------------------------
def quintic_coeffs(q0, v0, a0, qf, vf, af, T):
    """Coefficients c0..c5 of the quintic meeting all six boundary conditions.

    q(t)   = c0 + c1 t + c2 t^2 + c3 t^3 + c4 t^4 + c5 t^5
    q'(t)  = c1 + 2 c2 t + 3 c3 t^2 + 4 c4 t^3 + 5 c5 t^4
    q''(t) = 2 c2 + 6 c3 t + 12 c4 t^2 + 20 c5 t^3

    Rows: q(0)=q0, q'(0)=v0, q''(0)=a0, q(T)=qf, q'(T)=vf, q''(T)=af.
    """
    M = np.array([
        [1, 0, 0,     0,       0,        0],      # q(0)  = q0
        [0, 1, 0,     0,       0,        0],      # q'(0) = v0
        [0, 0, 2,     0,       0,        0],      # q''(0)= a0
        [1, T, T**2,  T**3,    T**4,     T**5],   # q(T)  = qf
        [0, 1, 2*T,   3*T**2,  4*T**3,   5*T**4], # q'(T) = vf
        [0, 0, 2,     6*T,     12*T**2,  20*T**3],# q''(T)= af
    ], dtype=float)
    b = np.array([q0, v0, a0, qf, vf, af], dtype=float)
    return np.linalg.solve(M, b)


# ---------------------------------------------------------------------------
# 2. Polynomial evaluation: returns (q, v, a) for any t (scalar or array)
# ---------------------------------------------------------------------------
def poly_eval(c, t):
    """(q, v, a) of the polynomial with coefficients c (c[i] multiplies t**i) at time(s) t.

    Uses Horner-style evaluation. For a scalar t the outputs are scalars;
    for an array t they are arrays of the same shape.
    """
    c = np.asarray(c, dtype=float)
    t = np.asarray(t, dtype=float)

    # q = sum c_i t^i
    q = np.zeros_like(t)
    for i in range(len(c) - 1, -1, -1):
        q = q * t + c[i]

    # v = sum i c_i t^(i-1)
    v = np.zeros_like(t)
    for i in range(len(c) - 1, 0, -1):
        v = v * t + i * c[i]

    # a = sum i(i-1) c_i t^(i-2)
    a = np.zeros_like(t)
    for i in range(len(c) - 1, 1, -1):
        a = a * t + i * (i - 1) * c[i]

    # collapse 0-d arrays back to Python floats for scalar callers
    if np.isscalar(t) or (isinstance(t, np.ndarray) and t.ndim == 0):
        return float(q), float(v), float(a)
    return q, v, a


# ---------------------------------------------------------------------------
# 3. Closed-form rest-to-rest profiles (normalised by s = t/T)
# ---------------------------------------------------------------------------
def cubic_rest_to_rest(q0, qf, T, t):
    """(q, v, a) of 3s^2 - 2s^3, s = clip(t/T, 0, 1).  (§2)"""
    t = np.asarray(t, dtype=float)
    s = np.clip(t / T, 0.0, 1.0)
    d = qf - q0
    q = q0 + d * (3*s**2 - 2*s**3)
    v = d * (6*s - 6*s**2) / T
    a = d * (6 - 12*s) / T**2
    # zero velocity/accel outside [0, T] (we clipped s, so v/a naturally vanish
    # for t<=0; for t>=T v=0 and a=0 because s=1)
    return q, v, a


def quintic_rest_to_rest(q0, qf, T, t):
    """(q, v, a) of 10s^3 - 15s^4 + 6s^5, s = clip(t/T, 0, 1).  (§3)"""
    t = np.asarray(t, dtype=float)
    s = np.clip(t / T, 0.0, 1.0)
    d = qf - q0
    q = q0 + d * (10*s**3 - 15*s**4 + 6*s**5)
    v = d * (30*s**2 - 60*s**3 + 30*s**4) / T
    a = d * (60*s - 180*s**2 + 120*s**3) / T**2
    return q, v, a


# ---------------------------------------------------------------------------
# 4. Minimum duration for a rest-to-rest quintic within v_max and a_max (§4)
# ---------------------------------------------------------------------------
def quintic_min_duration(delta, v_max, a_max):
    """Shortest T for a rest-to-rest quintic within both limits.

    For a rest-to-rest quintic, the peak velocity and acceleration (over the
    motion) are:
        v_peak = QUINTIC_VPEAK * delta / T
        a_peak = QUINTIC_APEAK * delta / T^2
    Requiring v_peak <= v_max  ->  T >= QUINTIC_VPEAK * delta / v_max
    Requiring a_peak <= a_max  ->  T >= sqrt(QUINTIC_APEAK * delta / a_max)
    So T_min = max of the two.
    """
    d = abs(delta)
    if d == 0.0:
        return 0.0
    return max(QUINTIC_VPEAK * d / v_max,
               np.sqrt(QUINTIC_APEAK * d / a_max))


# ---------------------------------------------------------------------------
# 5. Trapezoidal (bang-cruise-bang) profile duration (§5)
# ---------------------------------------------------------------------------
def trapezoid_duration(delta, v_max, a_max):
    """(T, is_triangular) for the trapezoidal profile.

    The distance needed just to reach v_max and stop again is
        d_reach = v_max^2 / a_max.
    - If delta >  d_reach: full trapezoid (accel, cruise, decel).
          T = delta/v_max + v_max/a_max
    - If delta <= d_reach: triangular profile (accel then decel, never
      reaches v_max).  Peak velocity is v_pk = sqrt(delta * a_max),
      so T = 2 * v_pk / a_max = 2 sqrt(delta / a_max).
    """
    d = abs(delta)
    if d == 0.0:
        return 0.0, True
    d_reach = v_max**2 / a_max
    if d > d_reach:
        return d / v_max + v_max / a_max, False
    return 2.0 * np.sqrt(d / a_max), True


# ---------------------------------------------------------------------------
# 6. Common duration across joints: slowest joint wins (§6)
# ---------------------------------------------------------------------------
def sync_duration(deltas, v_max, a_max):
    """Common T for several joints: the slowest joint wins.

    Each joint has its own delta_i; the duration required by joint i is
    quintic_min_duration(delta_i, v_max, a_max). The synchronised motion
    must run for the maximum of these so every joint stays within limits.
    """
    deltas = np.atleast_1d(np.asarray(deltas, dtype=float))
    if deltas.size == 0:
        return 0.0
    return max(quintic_min_duration(float(d), v_max, a_max) for d in deltas)