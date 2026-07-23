import numpy as np

from config import LINK_LENGTHS
from robot.dh import DH


class ForwardKinematics:

    def __init__(self):

        self.links = LINK_LENGTHS

    def compute(self, joint_angles):
        """
        Returns every joint position.

        Output

        [
          (0,0),
          (x1,y1),
          ...
          (xn,yn)
        ]
        """

        T = np.identity(3)

        positions = [(0, 0)]

        for theta, length in zip(joint_angles, self.links):

            T = T @ DH.transform(theta, length)

            x = T[0, 2]
            y = T[1, 2]

            positions.append((x, y))

        return positions

    def end_effector(self, joint_angles):

        return self.compute(joint_angles)[-1]