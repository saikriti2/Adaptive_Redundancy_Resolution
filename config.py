"""
Global Configuration
"""

# ------------------------------
# Robot Parameters
# ------------------------------

NUM_JOINTS = 7

LINK_LENGTHS = [
    0.35,
    0.30,
    0.25,
    0.20,
    0.18,
    0.15,
    0.12
]

# Initial joint angles (radians)

INITIAL_THETA = [
    0.0,
    0.3,
    -0.4,
    0.2,
    -0.5,
    0.4,
    0.0
]

# Joint Limits

JOINT_MIN = [
    -3.14,
    -2.0,
    -2.5,
    -3.14,
    -2.0,
    -2.5,
    -3.14
]

JOINT_MAX = [
    3.14,
    2.0,
    2.5,
    3.14,
    2.0,
    2.5,
    3.14
]

# Damped Least Squares

LAMBDA = 0.08

# Dynamic Weight Limits

MIN_WEIGHT = 0.1
MAX_WEIGHT = 10.0

# Simulation

DT = 0.05

TOTAL_TIME = 20

# End-effector target

TARGET = [1.0, 0.8]

# Obstacle

OBSTACLE_RADIUS = 0.12

OBSTACLE_SPEED = 0.004