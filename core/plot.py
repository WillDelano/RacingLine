import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import matplotlib.pyplot as plt
from constraints import Constraints
import spline
from data import plotter

def findLapTime(track, maxSpeed):
    dist = 0.0
    time = 0.0
    for i in range(len(track) - 1):
        dist = np.linalg.norm(track[i + 1] - track[i])
        time += dist / maxSpeed[i]

    return time

points = np.array([
    [0,0,0],
    [100,0,0],
    [100,100,0],
    [0,100,0]
])
widths = [10]*len(points)

# Build the spline
track = spline.TrackSpline(points, widths)
racingLine = track.sampled.copy()

# Compute curvature for interior points
constraints = Constraints(track.sampled)
constraints.findCurve()
# Compute max speed at each point
constraints.findMaxSpeed()

lapTime = findLapTime(track.sampled, constraints.maxSpeed)

plt.figure(figsize=(12,5))

s_values = np.linspace(0, track.length(), 500)
track_half_width = widths[0]/2
left_boundary = np.array([track.position(s)[:2] + track.normal(s)[:2]*track_half_width for s in s_values])
right_boundary = np.array([track.position(s)[:2] - track.normal(s)[:2]*track_half_width for s in s_values])

# Track layout
plt.subplot(1,3,1)  # first of three subplots
plt.plot(track.sampled[:,0], track.sampled[:,1], 'k:', label='Center line')
plt.plot(left_boundary[:,0], left_boundary[:,1], 'r--', label='Left boundary')
plt.plot(right_boundary[:,0], right_boundary[:,1], 'r--', label='Right boundary')
plt.plot(racingLine[:,0], racingLine[:,1], 'b-', label='Racing Line')
plt.title("Track Layout")
plt.xlabel("x")
plt.ylabel("y")
plt.axis('equal')
plt.legend()

textstr = f"Lap time: {lapTime:.2f} s"
props = dict(boxstyle='round', facecolor='white', alpha=0.8)  # nice white box
plt.text(0.05, 0.95, textstr, transform=plt.gca().transAxes, fontsize=12,
         verticalalignment='top', bbox=props)

# Curvature plot
plt.subplot(1,3,2)
plt.plot(constraints.curvature, label='Curvature', color='blue')
plt.title("Curvature along Track")
plt.xlabel("Sample Index")
plt.ylabel("Curvature (1/m)")
plt.legend()

# Max speed plot
plt.subplot(1,3,3)
plt.plot(constraints.maxSpeed, label='Max Speed', color='red')
plt.title("Max Speed along Track")
plt.xlabel("Sample Index")
plt.ylabel("Speed (m/s)")
plt.legend()

plt.tight_layout()
plt.show()