import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation


def run_animation(robot):

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.set_xlim(-2, 2)
    ax.set_ylim(-2, 2)

    ax.set_aspect("equal")

    ax.grid(True)

    line, = ax.plot([], [], "-o", lw=4)

    end_point, = ax.plot([], [], "ro", markersize=10)

    t = [0]

    def update(frame):

        robot.rotate_joint(0, 0.01)

        robot.rotate_joint(2, -0.008)

        robot.rotate_joint(4, 0.006)

        pts = robot.get_positions()

        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]

        line.set_data(xs, ys)

        end = pts[-1]

        end_point.set_data([end[0]], [end[1]])

        t[0] += 1

        return line, end_point

    ani = FuncAnimation(
        fig,
        update,
        frames=600,
        interval=25,
        blit=True
    )

    plt.show()