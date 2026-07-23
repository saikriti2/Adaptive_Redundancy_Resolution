# Adaptive Manipulability Weighted Redundancy Resolution

## Project Goal

Design a 7-DOF redundant manipulator capable of

- Following an end-effector trajectory
- Avoiding singularities
- Avoiding joint limits
- Avoiding moving obstacles
- Dynamically adapting null-space weights

## Mathematical Concepts

- Denavit-Hartenberg Parameters
- Forward Kinematics
- Jacobian Matrix
- Singular Value Decomposition
- Manipulability Ellipsoid
- Weighted Moore-Penrose Pseudoinverse
- Null Space Projection
- Gradient Projection Method
- Dynamic Cost Function

## Folder Structure

robot/
Forward kinematics

Jacobian

Manipulability

Weighted pseudoinverse

optimization/
Dynamic weight computation

simulation/
Visualization

Moving obstacles

baseline/
Comparison with DLS

utils/
Graphs