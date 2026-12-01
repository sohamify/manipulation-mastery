"""
Module 2 lab — discrete PID and a velocity-joint simulator (Step 2 maths, sections 7–8).
Fill in each TODO (the lab doc walks you through them).
Run:  python3 -m pytest test_pid.py -v
"""
from collections import deque

import numpy as np


class PID:
    def __init__(self, kp, ki=0.0, kd=0.0, dt=0.002, i_limit=np.inf):
        self.kp, self.ki, self.kd, self.dt, self.i_limit = kp, ki, kd, dt, i_limit
        self.reset()

    def reset(self):
        """(given)"""
        self.integral = 0.0
        self.prev_error = None

    def step(self, error, v_ff=0.0):
        """One control cycle: P + clamped I + D (zero on the first call) + feedforward.  (§7)"""
        # I: accumulate, then clamp (anti-windup)
        self.integral = float(np.clip(self.integral + error*self.dt, -self.i_limit, self.i_limit))
        # D: zero on the very first call, otherwise backward difference
        deriv = 0.0 if self.prev_error is None else (error - self.prev_error)/self.dt
        self.prev_error = error
        return self.kp*error + self.ki*self.integral + self.kd*deriv + v_ff


def simulate(pid, ref, ref_vel, use_ff=True, disturbance=0.0, delay_steps=0, q0=0.0):
    """Velocity-commanded joint:  q[k+1] = q[k] + (u_applied - disturbance) * dt.
    u_applied is u delayed by `delay_steps` cycles (a FIFO of zeros at the start).
    Returns (q, e) arrays, both recorded BEFORE each update.  (§7–8)"""
    pid.reset()
    q = q0
    pipe = deque([0.0] * delay_steps)          # commands "in flight"
    qs, es = np.zeros(len(ref)), np.zeros(len(ref))
    for k in range(len(ref)):
        e = ref[k] - q
        u = pid.step(e, ref_vel[k] if use_ff else 0.0)
        pipe.append(u)
        u_applied = pipe.popleft()             # with delay_steps=0 this is u itself
        qs[k], es[k] = q, e
        q = q + (u_applied - disturbance) * pid.dt   # the velocity-joint model
    return qs, es
