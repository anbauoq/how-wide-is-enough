"""Parameterized target families used in the approximation experiments."""

import numpy as np


def affine(x, slope=2.0, intercept=1.0):
    return slope * x + intercept


def polynomial(x, cubic=1.0, quadratic=0.0, linear=-1.0, constant=0.0):
    return cubic * x**3 + quadratic * x**2 + linear * x + constant


def sinusoidal(x, amplitude=1.0, frequency=2 * np.pi, phase=0.0, offset=0.0):
    return amplitude * np.sin(frequency * x + phase) + offset


def exponential(x, amplitude=1.0, rate=1.0, offset=0.0):
    return amplitude * np.exp(rate * x + offset)


def absolute(x, slope=1.0, offset=0.0):
    return np.abs(slope * x) + offset


def blanc_manger(x):
    result = 0
    for n in range(1000):
        distance_to_closest_integer = np.abs(
            np.round(x * (2**n)) - x * (2**n)
        )
        result += distance_to_closest_integer / (2**n)
    return result
