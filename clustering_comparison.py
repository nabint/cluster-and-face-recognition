import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.datasets import load_iris, load_wine
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


RESULTS_DIR = Path(__file__).resolve().parent / "results"
CSV_DIR = RESULTS_DIR / "csv"
GRAPH_DIR = RESULTS_DIR / "visualizations"


METHODS = ("l1", "l2", "mahalanobis", "cosine", "whitened_cosine")
COSINE_METHODS = ("cosine", "whitened_cosine")
BAND_DATASET = "Parallel bands"
BAND_SEED = 417
START_SEED = 2026
NUM_CLUSTERS = 3
NUM_STARTS = 30
MAX_ITERATIONS = 300
COVARIANCE_RIDGE = 1e-6


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_datasets():
    iris = load_iris()
    wine = load_wine()

    # Generate three tilted bands by sampling along and across each band's center.
    rng = np.random.default_rng(BAND_SEED)
    along_band = np.array([1.0, 1.0]) / np.sqrt(2.0)
    across_band = np.array([-1.0, 1.0]) / np.sqrt(2.0)
    points_per_band = 100
    bands = []
    for offset in (-3.0, 0.0, 3.0):
        along = rng.normal(0.0, 5.0, (points_per_band, 1))
        across = rng.normal(offset, 0.32, (points_per_band, 1))
        bands.append(along * along_band + across * across_band)

    band_labels = np.repeat(np.arange(len(bands)), points_per_band)
    return [
        ("Iris", iris.data, iris.target),
        ("Wine", wine.data, wine.target),
        (BAND_DATASET, np.vstack(bands), band_labels),
    ]


def normalize_rows(data):
    """Make each nonzero row a unit vector."""
    lengths = np.linalg.norm(data, axis=1, keepdims=True)
    return np.divide(data, lengths, out=np.zeros_like(data), where=lengths > 0)


def prepare_features(data):
    feature_std = data.std(axis=0)
    centered = data - data.mean(axis=0)
    standardized = centered / np.where(feature_std > 0, feature_std, 1.0)

    # Whitening lets Euclidean distance account for correlated features.
    covariance = np.cov(standardized, rowvar=False, ddof=1)
    variances, directions = np.linalg.eigh(covariance)
    scales = 1.0 / np.sqrt(np.maximum(variances, 0.0) + COVARIANCE_RIDGE)
    whitening = (directions * scales) @ directions.T
    whitened = standardized @ whitening

    return {
        "l1": standardized,
        "l2": standardized,
        "mahalanobis": whitened,
        "cosine": normalize_rows(standardized),
        "whitened_cosine": normalize_rows(whitened),
        "l1_mean": standardized,
    }


def point_losses(data, centers, method):
    """Compute the loss for every point and center pair."""
    if method in COSINE_METHODS:
        # Unit vectors have a dot product equal to their cosine similarity.
        return 1.0 - np.clip(data @ centers.T, -1.0, 1.0)
    if method in ("l1", "l1_mean"):
        return cdist(data, centers, metric="cityblock")
    # Squaring the distance keeps the same nearest center.
    return cdist(data, centers, metric="sqeuclidean")


def assign_points(losses):
    labels = losses.argmin(axis=1)
    cluster_sizes = np.bincount(labels, minlength=losses.shape[1])
    assigned_losses = losses[np.arange(len(labels)), labels]
    for empty_cluster in np.flatnonzero(cluster_sizes == 0):
        # Move the worst-fitting point whose current cluster can spare it.
        can_move = cluster_sizes[labels] > 1
        point = np.argmax(np.where(can_move, assigned_losses, -np.inf))
        cluster_sizes[labels[point]] -= 1
        labels[point] = empty_cluster
        cluster_sizes[empty_cluster] = 1
    return labels


def update_centers(data, labels, centers, method):
    updated = centers.copy()
    for cluster in range(len(centers)):
        members = data[labels == cluster]
        if method == "l1":
            # Each feature's median minimizes the sum of absolute differences.
            updated[cluster] = np.median(members, axis=0)
        elif method in COSINE_METHODS:
            direction = members.sum(axis=0)
            length = np.linalg.norm(direction)
            if length > 0:
                updated[cluster] = direction / length
        else:
            updated[cluster] = members.mean(axis=0)
    return updated


def fit_clusters(data, method, start_rows):
    """Assign points and move centers until assignments settle or the run stops."""
    centers = data[start_rows].copy()
    previous_labels = None
    seen_labels = set()
    status = "iteration_limit"
    for _ in range(MAX_ITERATIONS):
        labels = assign_points(point_losses(data, centers, method))
        if np.array_equal(labels, previous_labels):
            status = "fixed_point"
            break

        centers = update_centers(data, labels, centers, method)
        if method == "l1_mean":
            # A mean update with L1 can revisit an earlier set of assignments.
            label_key = labels.tobytes()
            if label_key in seen_labels:
                status = "cycle"
                break
            seen_labels.add(label_key)
        previous_labels = labels

    losses = point_losses(data, centers, method)
    total_loss = float(losses[np.arange(len(labels)), labels].sum())
    return labels, total_loss, status


def match_cluster_labels(known_labels, cluster_labels):
    """Match clusters one-to-one with known classes for accuracy and plotting."""
    classes, known_ids = np.unique(known_labels, return_inverse=True)
    clusters, cluster_ids = np.unique(cluster_labels, return_inverse=True)
    overlap = np.zeros((len(classes), len(clusters)), dtype=int)
    np.add.at(overlap, (known_ids, cluster_ids), 1)

    matched_classes, matched_clusters = linear_sum_assignment(-overlap)
    class_for_cluster = np.full(len(clusters), -1)
    class_for_cluster[matched_clusters] = matched_classes
    return known_ids, class_for_cluster[cluster_ids]


def evaluate_method(dataset_name, data, known_labels, method, starts):
    ari_scores = []
    status_counts = Counter()
    best_rank = None
    for start_number, start_rows in enumerate(starts, start=1):
        labels, loss, status = fit_clusters(data, method, start_rows)
        status_counts[status] += 1
        ari_scores.append(adjusted_rand_score(known_labels, labels))

        # A converged fit ranks first. Within either group, the lower loss wins.
        rank = (status != "fixed_point", loss)
        if best_rank is None or rank < best_rank:
            best_rank = rank
            best_start = start_number
            best_labels = labels

    if best_rank is None:
        raise ValueError("At least one starting set is required.")

    known_ids, matched_ids = match_cluster_labels(known_labels, best_labels)
    correct = int(np.count_nonzero(known_ids == matched_ids))
    ari = np.asarray(ari_scores)
    summary = {
        "dataset": dataset_name,
        "method": method,
        "selected_start": best_start,
        "objective": best_rank[1],
        "matched_correct": correct,
        "accuracy": correct / len(known_labels),
        "ari": ari_scores[best_start - 1],
        "nmi": normalized_mutual_info_score(
            known_labels, best_labels, average_method="arithmetic"
        ),
        "mean_ari": ari.mean(),
        "sd_ari": ari.std(ddof=0),
        "min_ari": ari.min(),
        "max_ari": ari.max(),
        "converged_starts": status_counts["fixed_point"],
        "cycling_starts": status_counts["cycle"],
        "capped_starts": status_counts["iteration_limit"],
    }
    return summary, best_labels


def plot_bands(points, known_labels, selected_labels):
    reference, euclidean = match_cluster_labels(known_labels, selected_labels["l2"])
    _, whitened_cosine = match_cluster_labels(
        known_labels, selected_labels["whitened_cosine"]
    )
    panels = (
        ("Reference bands", reference),
        ("Euclidean (L2)", euclidean),
        ("Whitened cosine", whitened_cosine),
    )
    band_styles = (("#235b8b", "o"), ("#d17e16", "^"), ("#19755c", "s"))
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    figure, axes = plt.subplots(1, 3, figsize=(7.15, 2.62), sharex=True, sharey=True)
    for axis, (title, labels) in zip(axes, panels):
        axis.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
        for band, (color, marker) in enumerate(band_styles):
            band_points = points[labels == band]
            axis.scatter(
                band_points[:, 0], band_points[:, 1], s=11, color=color, marker=marker,
                alpha=0.85, linewidths=0.22, edgecolors="white",
            )
        axis.set(
            xlabel="Feature 1", xlim=(-14.5, 14.5), ylim=(-14.5, 14.5),
            xticks=(-10, 0, 10), yticks=(-10, 0, 10),
        )
        axis.set_aspect("equal", adjustable="box")
        axis.tick_params(length=2.5, color="#787f82", labelsize=7.8)
    axes[0].set_ylabel("Feature 2")

    handles = []
    for band, (color, marker) in enumerate(band_styles, start=1):
        handles.append(
            Line2D([], [], linestyle="", marker=marker, markerfacecolor=color,
                   markeredgecolor="none", markersize=6, label=f"Band {band}")
        )
    figure.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    figure.subplots_adjust(wspace=0.27, left=0.07, right=0.993, top=0.88, bottom=0.25)
    figure.savefig(
        GRAPH_DIR / "bands.png", dpi=300, bbox_inches="tight", pad_inches=0.025
    )
    plt.close(figure)


def run_clustering():
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    datasets = load_datasets()
    dataset_seeds = np.random.SeedSequence(START_SEED).spawn(len(datasets))
    summaries = []
    sensitivity = []

    for (name, points, known_labels), seed in zip(datasets, dataset_seeds):
        features = prepare_features(points)
        rng = np.random.default_rng(seed)
        # Share starting rows across methods. A zero vector cannot be a cosine center.
        eligible_rows = np.flatnonzero(np.linalg.norm(features["cosine"], axis=1) > 0)
        starts = [
            rng.choice(eligible_rows, size=NUM_CLUSTERS, replace=False)
            for _ in range(NUM_STARTS)
        ]

        labels_for_plot = {}
        for method in (*METHODS, "l1_mean"):
            summary, labels = evaluate_method(
                name, features[method], known_labels, method, starts
            )
            if method == "l1_mean":
                sensitivity.append(summary)
            else:
                summaries.append(summary)
            if name == BAND_DATASET and method in ("l2", "whitened_cosine"):
                labels_for_plot[method] = labels

        if name == BAND_DATASET:
            plot_bands(points, known_labels, labels_for_plot)

    write_csv(CSV_DIR / "clustering_summary.csv", summaries)
    write_csv(CSV_DIR / "l1_mean_sensitivity.csv", sensitivity)
    print(f"{'Dataset':<16} {'Method':<17} {'Accuracy':>9} {'ARI':>8} {'NMI':>8}")
    for row in summaries:
        print(
            f"{row['dataset']:<16} {row['method']:<17} {row['accuracy']:>9.3%} "
            f"{row['ari']:>8.3f} {row['nmi']:>8.3f}"
        )


if __name__ == "__main__":
    plt.switch_backend("Agg")
    with plt.rc_context():
        run_clustering()
    print(f"Saved tables and graphs in {RESULTS_DIR}")
