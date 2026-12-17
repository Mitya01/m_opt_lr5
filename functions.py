"""Двумерная функция Букина N.6."""
import numpy as np


def bukin6(x):
    x1, x2 = x
    return 100 * np.sqrt(abs(x2 - 0.01 * x1**2)) + 0.01 * abs(x1 + 10)


BOUNDS = [(-15.0, -5.0), (-3.0, 3.0)]
