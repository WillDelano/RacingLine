import numpy as np
import matplotlib.pyplot as plt

# --- TrackSpline class with periodic Catmull-Rom ---
class TrackSpline:
    def __init__(self, points, widths=None):
        self.points = np.array(points)
        self.widths = widths if widths is not None else np.ones(len(points))*10
        self.sampled = self._interpolate_spline_periodic(self.points, 500)
        self.lengths = np.cumsum(np.r_[0, np.linalg.norm(np.diff(self.sampled, axis=0), axis=1)])

    # Catmull-Rom formula
    def _catmull_rom(self, p0, p1, p2, p3, t):
        t2 = t*t
        t3 = t2*t
        return 0.5*((2*p1) + (-p0+p2)*t + (2*p0 -5*p1 +4*p2 -p3)*t2 + (-p0 +3*p1 -3*p2 +p3)*t3)

    # Periodic interpolation for closed-loop
    def _interpolate_spline_periodic(self, points, num_points=500):
        N = len(points)
        sampled = []
        for i in range(N):
            p0 = points[(i-1) % N]
            p1 = points[i]
            p2 = points[(i+1) % N]
            p3 = points[(i+2) % N]
            for t in np.linspace(0,1,num_points//N):
                sampled.append(self._catmull_rom(p0,p1,p2,p3,t))
        return np.array(sampled)

    def length(self):
        return self.lengths[-1]

    def position(self, s):
        s = np.clip(s, 0, self.length())
        idx = np.searchsorted(self.lengths, s)
        return self.sampled[idx]

    def tangent(self, s):
        idx = np.searchsorted(self.lengths, s)
        if idx >= len(self.sampled)-1:
            idx = len(self.sampled)-2
        return self.sampled[idx+1] - self.sampled[idx]

    def normal(self, s):
        t = self.tangent(s)
        n = np.array([-t[1], t[0], 0])
        return n / (np.linalg.norm(n[:2]) + 1e-8)
