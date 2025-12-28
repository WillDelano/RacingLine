import sys
import os
# Get the path to the project root and add it to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
from core import spline

FRICTION = 1.0
GRAVITY = 9.81
LAT_ACCEL = FRICTION*GRAVITY

class Constraints:
    def __init__(self, track):
        self.track = track
        self.curvature = np.zeros(len(track))
        self.maxSpeed = np.zeros(len(track))

    def findCurve(self):
        self.track
        x = self.track[:,0]
        y = self.track[:,1]
        valid = True

        for i in range(1, len(self.track) - 1):
            dx = x[i+1] - x[i-1]
            dy = y[i+1] - y[i-1]
            ddx = x[i+1] - 2*x[i] + x[i-1]
            ddy = y[i+1] - 2*y[i] + y[i-1]

            #add epsilon in case of small curve trying to divide by 0
            eps = 1e-6
            curve = abs(dx*ddy - dy*ddx) / max((dx**2 + dy**2)**1.5, eps)

            #logic to removed mirrored 0 curvature
            if curve == 0 and (ddx != 0 or ddy != 0):
                if i != 1:
                    self.curvature[i] = self.curvature[i-1]
                else:
                   raise ValueError("An error occurred: invalid mnirrored starting pos.")
            else:
                self.curvature[i] = curve

            #assign end points that were skipped to close neighbors
            self.curvature[0] = self.curvature[1]
            self.curvature[-1] = self.curvature[-2]

    def findMaxSpeed(self):
        eps = 1e-6
        for i in range(1, len(self.track) - 1):
            self.maxSpeed[i] = sqrt(LAT_ACCEL / max(self.curvature[i], eps))

        #assign end points that were skipped to close neighbors
        self.maxSpeed[0] = self.maxSpeed[1]
        self.maxSpeed[-1] = self.maxSpeed[-2]
