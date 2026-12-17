"""PID controller for the heading error (PROJECT.md section 4.1)."""

import math


def wrap_angle(angle):
    """The same angle in rad, mapped to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def clip(value, limit):
    return max(-limit, min(limit, value))


class PID:
    """PID on an angle error in rad, called once every dt seconds.

    The error and its change between calls are wrapped to [-pi, pi), so an
    error crossing +/-pi does not cause a jump. Anti-windup: the integral of
    the error is kept within +/-integral_limit. The output is kept within
    +/-output_limit.
    """

    def __init__(self, kp, ki, kd, dt, output_limit, integral_limit):
        if dt <= 0:
            raise ValueError(f"dt must be > 0, got {dt}")
        if output_limit < 0 or integral_limit < 0:
            raise ValueError("limits must be >= 0")
        self.kp, self.ki, self.kd = kp, ki, kd
        self.dt = dt
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self.reset()

    def reset(self):
        """Forget the integral and the previous error, e.g. at a new episode."""
        self.integral = 0.0
        self.prev_error = None

    def update(self, error):
        """Control output for this error."""
        error = wrap_angle(error)
        self.integral = clip(self.integral + error * self.dt, self.integral_limit)
        if self.prev_error is None:
            derivative = 0.0  # no previous error on the first call
        else:
            derivative = wrap_angle(error - self.prev_error) / self.dt
        self.prev_error = error
        output = self.kp * error + self.ki * self.integral + self.kd * derivative
        return clip(output, self.output_limit)
