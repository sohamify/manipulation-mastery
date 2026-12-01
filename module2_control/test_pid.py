"""Tests for pid_sim.py — they reproduce the Step 2 worked examples (section 7 and 8)."""
import numpy as np
from pid_sim import PID, simulate

DT = 0.002


def ramp(v=0.5, n=1500):
    t = np.arange(n) * DT
    return v * t, np.full(n, v)


def test_p_only_converges_with_factor_0_9():
    ref = np.ones(50); vel = np.zeros(50)
    _, e = simulate(PID(50, dt=DT), ref, vel)
    assert np.isclose(e[1] / e[0], 0.9)


def test_stability_limit_without_delay():
    ref = np.ones(200); vel = np.zeros(200)
    _, e_ok = simulate(PID(900, dt=DT), ref, vel)
    _, e_bad = simulate(PID(1100, dt=DT), ref, vel)
    assert abs(e_ok[-1]) < 1e-6 and abs(e_bad[-1]) > 1e3


def test_ramp_lag_is_v_over_kp():
    ref, vel = ramp()
    _, e = simulate(PID(50, dt=DT), ref, vel, use_ff=False)
    assert np.isclose(e[-1], 0.5 / 50, atol=1e-6)        # 0.010 rad


def test_feedforward_removes_ramp_lag():
    ref, vel = ramp()
    _, e = simulate(PID(50, dt=DT), ref, vel, use_ff=True)
    assert abs(e[-1]) < 1e-9


def test_disturbance_needs_integral():
    ref, vel = ramp(n=5000)
    _, e_p = simulate(PID(50, dt=DT), ref, vel, disturbance=0.2)
    _, e_pi = simulate(PID(50, ki=500, dt=DT), ref, vel, disturbance=0.2)
    assert np.isclose(e_p[-1], 0.2 / 50, atol=1e-6)       # 0.004 rad
    assert abs(e_pi[-1]) < 1e-6


def test_one_step_delay_halves_stable_gain():
    ref = np.ones(3000); vel = np.zeros(3000)
    _, e_ok = simulate(PID(450, dt=DT), ref, vel, delay_steps=1)
    _, e_bad = simulate(PID(550, dt=DT), ref, vel, delay_steps=1)
    assert abs(e_ok[-1]) < 1e-6 and abs(e_bad[-1]) > 1.0


def test_integral_clamp_limits_windup():
    pid = PID(1.0, ki=10.0, dt=DT, i_limit=0.05)
    for _ in range(10000):          # joint blocked: error stuck at 1 rad for 20 s
        pid.step(1.0)
    assert np.isclose(pid.integral, 0.05)
