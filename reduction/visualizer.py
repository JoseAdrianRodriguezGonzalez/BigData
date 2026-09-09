import logging
import matplotlib
matplotlib.use("Agg")  # backend no interactivo, seguro para correr en servidor/WSL2 sin display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
logging.basicConfig(level=logging.INFO, format='%(message)s')


def plot_2d_projection(X_2d, y, title, output_path, sample_size=10000, random_state=42):
    if X_2d.shape[1] < 2:
        logging.warning("plot_2d_projection needs at least 2 components; skipping plot.")
        return None
    n = X_2d.shape[0]
    if n > sample_size:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(n, size=sample_size, replace=False)
        X_plot, y_plot = X_2d[idx], np.asarray(y)[idx]
    else:
        X_plot, y_plot = X_2d, np.asarray(y)

    codes, uniques = pd.factorize(y_plot)
    n_classes = len(uniques)

    cmap = plt.get_cmap("tab10")
    norm = plt.Normalize(vmin=0, vmax=max(n_classes - 1, 1))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(X_plot[:, 0], X_plot[:, 1], c=codes, cmap=cmap, norm=norm, s=6, alpha=0.6)
    ax.set_title(title)
    ax.set_xlabel("Componente 1")
    ax.set_ylabel("Componente 2")

    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(norm(i)), markersize=8)
        for i in range(n_classes)
    ]
    legend = ax.legend(handles, [str(u) for u in uniques], title="Clase", loc="best", fontsize="small")
    ax.add_artist(legend)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)

    logging.info(f"Scatter 2D saved to {output_path}")
    return output_path
