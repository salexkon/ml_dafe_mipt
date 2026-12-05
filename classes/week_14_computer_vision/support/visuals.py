"""Small labelled views for the computer vision lecture."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np


INK = "#18364a"
COLORS = ("#1e9882", "#9953aa", "#dd771c")


def panels(titles, arrays, palettes=None):
    figure, axes = plt.subplots(1, len(arrays), figsize=(3.3 * len(arrays), 2.8),
                                squeeze=False, layout="constrained")
    for idx, (axis, title, array) in enumerate(zip(axes[0], titles, arrays)):
        cmap = "gray" if palettes is None else palettes[idx]
        axis.imshow(array, cmap=cmap, interpolation="nearest",
                    vmin=0 if cmap == "gray" else None, vmax=1 if cmap == "gray" else None)
        axis.set_title(title, color=INK, fontsize=11)
        axis.axis("off")
    return figure, axes[0]


def draw_boxes(axis, boxes, labels, colors=COLORS, label_below=False):
    for i, ((x0, y0, x1, y1), label) in enumerate(zip(boxes, labels)):
        color = colors[i % len(colors)]
        axis.add_patch(Rectangle((x0-.5, y0-.5), x1-x0, y1-y0,
                                 edgecolor=color, fill=False, linewidth=1.8))
        axis.text(x0-.5, y1 if label_below else max(0, y0-.65), label, fontsize=8, color="white",
                  va="top" if label_below or y0 < 5 else "bottom",
                  bbox={"facecolor": color, "edgecolor": "none", "pad": 1})


def similarity_matrix(similarity, images, texts):
    figure, axis = plt.subplots(figsize=(6, 2.7), layout="constrained")
    axis.imshow(similarity, cmap="GnBu", vmin=0, vmax=.4, aspect="auto")
    axis.set_xticks(np.arange(len(texts)), texts)
    axis.xaxis.tick_top()
    axis.set_yticks(np.arange(len(images)), images)
    axis.tick_params(length=0)
    for row, scores in enumerate(similarity):
        for column, value in enumerate(scores):
            axis.text(column, row, f"{value:.3f}", ha="center", va="center",
                      color="white" if value >= .25 else INK, fontsize=15)
        axis.add_patch(Rectangle((scores.argmax()-.47, row-.45), .94, .9, fill=False,
                                 edgecolor="#e8a051", linewidth=2))
    plt.show()


def motion_views(support, times, shown, height, filtered):
    from PIL import Image

    frames = np.asarray(Image.open(support / "pose_frames.jpg"))
    panels([f"{times[i]:.2f} с" for i in shown], np.split(frames, 3, axis=1))
    plt.show()

    figure, axis = plt.subplots(figsize=(8, 2.7), layout="constrained")
    axis.plot(times, height, ".-", label="модель", color="#647885")
    axis.plot(times, filtered, lw=2, label="среднее по трём кадрам", color="#128670")
    for timestamp in times[shown]:
        axis.axvline(timestamp, color="#ccd7df", lw=1, zorder=-1)
    axis.set(xlabel="Время, с", ylabel="Высота в кадре (0–1)",
             title="Высота правого запястья")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    plt.show()

    hand = np.asarray(Image.open(support / "hand_points.jpg"))
    panels(["Фото кисти", "Точки модели · пальцы соединены по порядку суставов"],
           np.split(hand, 2, axis=1))
    plt.show()
