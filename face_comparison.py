import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy.linalg import eigh, svd
from scipy.spatial.distance import cdist


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CSV_DIR = RESULTS_DIR / "csv"
GRAPH_DIR = RESULTS_DIR / "visualizations"

# We can set this to True to mark eyes by hand instead of running the experiments.
ANNOTATE_EYES = False
SUPPLIED_ANCHORS = DATA_DIR / "eye_anchors.csv"
NEW_ANCHORS = DATA_DIR / "my_eye_anchors.csv"
ANCHORS = SUPPLIED_ANCHORS


TRAINING_PER_SUBJECT = 7
SPLITS = 30
FIRST_SEED = 2026
IMAGE_SIZE = (64, 64)
TARGET_LEFT = np.array([16.0, 22.0])
TARGET_RIGHT = np.array([48.0, 22.0])
RIDGE_FACTOR = 1e-4


def write_csv(path, rows, mode="w"):
    with path.open(mode, newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@dataclass
class Face:
    subject: str
    path: Path
    left_eye: np.ndarray
    right_eye: np.ndarray


def read_faces(anchor_file):
    faces = []
    with anchor_file.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            left_eye = np.array([float(row["left_x"]), float(row["left_y"])])
            right_eye = np.array([float(row["right_x"]), float(row["right_y"])])
            if not np.isfinite([left_eye, right_eye]).all() or right_eye[0] <= left_eye[0]:
                raise ValueError(f"Invalid eye coordinates for {row['image']}.")
            image_path = anchor_file.parent / row["image"]
            faces.append(Face(row["subject"], image_path, left_eye, right_eye))
    if not faces or len({face.path for face in faces}) != len(faces):
        raise ValueError("The anchor CSV must contain unique image paths.")
    return faces


def align_face(face):
    """Rotate and scale the photo so its eyes land at the marked crop points."""
    with Image.open(face.path) as source:
        width, height = source.size
        for x, y in (face.left_eye, face.right_eye):
            if not (0 <= x < width and 0 <= y < height):
                raise ValueError(f"Eye point outside image {face.path}.")

        eye_line = face.right_eye - face.left_eye
        eye_distance = np.linalg.norm(eye_line)
        cosine, sine = eye_line / eye_distance
        crop_scale = np.linalg.norm(TARGET_RIGHT - TARGET_LEFT) / eye_distance
        
        # Pillow asks where each crop pixel came from in the original image.
        crop_to_source = np.array([[cosine, -sine], [sine, cosine]]) / crop_scale
        offset = face.left_eye - crop_to_source @ TARGET_LEFT
        
        # The marks use pixel centers. Pillow measures from pixel edges.
        offset = offset + 0.5 - crop_to_source @ np.array([0.5, 0.5])
        a, b = crop_to_source[0]
        d, e = crop_to_source[1]
        
        return source.convert("L").transform(
            IMAGE_SIZE, Image.Transform.AFFINE,
            (a, b, offset[0], d, e, offset[1]),
            resample=Image.Resampling.BILINEAR, fillcolor=0,
        )


# This is a pca function which finds the directions with the most variation in the training faces.
def pca_basis(centered_faces):
    _, singular_values, directions = svd(centered_faces, full_matrices=False)
    threshold = singular_values[0] * max(centered_faces.shape) * np.finfo(float).eps
    rank = np.count_nonzero(singular_values > threshold)
    if rank < 20:
        raise ValueError(f"PCA with 20 features needs 20 varying directions. Found {rank}.")
    return directions[:rank].T


def fisherface_basis(centered_faces, subjects, pca):
    people = np.unique(subjects)
    feature_count = min(len(centered_faces) - len(people), pca.shape[1])
    direction_count = len(people) - 1
    if direction_count < 1 or feature_count < direction_count:
        raise ValueError("Fisherfaces needs enough training images in two or more classes.")
    pca_subset = pca[:, :feature_count]
    projected_faces = centered_faces @ pca_subset
    overall_mean = projected_faces.mean(axis=0)
    within_subjects = np.zeros((feature_count, feature_count))
    between_subjects = np.zeros_like(within_subjects)

    # Measure variation within each person's photos and between their averages.
    for person in people:
        person_faces = projected_faces[subjects == person]
        person_mean = person_faces.mean(axis=0)
        residuals = person_faces - person_mean
        mean_difference = person_mean - overall_mean
        within_subjects += residuals.T @ residuals
        between_subjects += len(person_faces) * np.outer(mean_difference, mean_difference)

    average_variance = np.trace(within_subjects) / feature_count
    ridge = RIDGE_FACTOR * max(average_variance, np.finfo(float).eps)
    
    # The small diagonal addition keeps the LDA calculation stable.
    values, directions = eigh(between_subjects, within_subjects + ridge * np.eye(feature_count))
    order = np.argsort(values)[::-1][:direction_count]
    
    return pca_subset @ directions[:, order]


def nearest_subjects(training_features, test_features, training_subjects):
    distances = cdist(test_features, training_features, metric="sqeuclidean")
    nearest = distances.argmin(axis=1)
    return training_subjects[nearest]


# Shuffle each person's photos so every person is in both sets.
def split_indices(subjects, training_per_subject, seed):
    rng = np.random.default_rng(seed)
    training, testing = [], []
    for subject in np.unique(subjects):
        indices = np.flatnonzero(subjects == subject)
        if len(indices) <= training_per_subject:
            raise ValueError(f"{subject} needs more than {training_per_subject} images.")
        shuffled = rng.permutation(indices)
        training.extend(shuffled[:training_per_subject])
        testing.extend(shuffled[training_per_subject:])
    return np.array(training), np.array(testing)


def feature_bases(centered_faces, subjects):
    pca = pca_basis(centered_faces)
    return {
        "PCA_4": pca[:, :4],
        "PCA_20": pca[:, :20],
        "Fisherfaces": fisherface_basis(centered_faces, subjects, pca),
    }


def confusion_counts(truth, predicted, classes):
    indices = {subject: index for index, subject in enumerate(classes)}
    matrix = np.zeros((len(classes), len(classes)), dtype=int)
    for actual, prediction in zip(truth, predicted):
        matrix[indices[actual], indices[prediction]] += 1
    return matrix


def save_figure(figure, path):
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def show_alignment_eyes(axis, left, right):
    eyes = np.stack([left, right])
    axis.plot(
        eyes[:, 0], eyes[:, 1], "-o", color="black", markersize=4,
        linewidth=1, path_effects=[path_effects.withStroke(linewidth=2.7, foreground="white")],
    )


def alignment_figure(faces, images, output):
    classes = np.unique([face.subject for face in faces])
    fig, axes = plt.subplots(2, len(classes), figsize=(2.1 * len(classes), 4.5))
    for column, subject in enumerate(classes):
        index = next(i for i, face in enumerate(faces) if face.subject == subject)
        face = faces[index]
        with Image.open(face.path) as original:
            axes[0, column].imshow(original, cmap="gray", vmin=0, vmax=255)
        show_alignment_eyes(axes[0, column], face.left_eye, face.right_eye)
        axes[0, column].set_title(subject)
        axes[1, column].imshow(images[index], cmap="gray", vmin=0, vmax=1)
        show_alignment_eyes(axes[1, column], TARGET_LEFT, TARGET_RIGHT)
        for row in range(2):
            axes[row, column].set_xticks([])
            axes[row, column].set_yticks([])
    axes[0, 0].set_ylabel("Original and manual anchors")
    axes[1, 0].set_ylabel("Aligned 64 by 64 crop")
    save_figure(fig, output / "alignment_examples.png")


def basis_figure(bases, output):
    fig, axes = plt.subplots(2, 4, figsize=(8, 4.5))
    for row, (key, title) in enumerate([("PCA_4", "Eigenface"), ("Fisherfaces", "Fisherface")]):
        for component in range(4):
            weights = bases[key][:, component].reshape(IMAGE_SIZE[::-1])
            limit = abs(weights).max()
            axes[row, component].imshow(weights, cmap="gray", vmin=-limit, vmax=limit)
            axes[row, component].set_title(f"{title} {component + 1}", fontsize=10)
            axes[row, component].axis("off")
    save_figure(fig, output / "eigenfaces_fisherfaces.png")


def confusion_figure(confusions, classes, output):
    fig, axes = plt.subplots(1, len(confusions), figsize=(10.5, 3.5))
    for axis, (name, matrix) in zip(axes, confusions.items()):
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum(axis=1).max())
        axis.set_title(name.replace("_", " "))
        axis.set_xticks(range(len(classes)), classes)
        axis.set_yticks(range(len(classes)), classes)
        axis.set_xlabel("Predicted subject")
        axis.set_ylabel("True subject")
        for (row, column), count in np.ndenumerate(matrix):
            axis.text(column, row, str(count), ha="center", va="center",
                      color="white" if count > matrix.max() / 2 else "#17212b")
    save_figure(fig, output / "confusion_matrices.png")


def repeat_figure(correct_counts, test_images, output):
    names = list(correct_counts)
    values = [100 * (np.array(counts) / test_images) for counts in correct_counts.values()]
    fig, axis = plt.subplots(figsize=(6.5, 3.5))
    axis.boxplot(values, tick_labels=[name.replace("_", " ") for name in names],
                 showmeans=True)
    axis.set_ylabel("Accuracy (%)")
    axis.set_ylim(0, 103)
    axis.set_title(f"Accuracy across {len(values[0])} seeded splits")
    axis.grid(axis="y", alpha=0.2)
    save_figure(fig, output / "repeated_split_accuracy.png")


def summarize_splits(correct_counts, bases, test_images, seed):
    summaries = []
    for name, counts in correct_counts.items():
        accuracies = np.array(counts) / test_images
        summaries.append({
            "method": name, "components": bases[name].shape[1],
            "primary_seed": seed, "primary_correct": counts[0],
            "primary_test_images": test_images, "primary_accuracy": accuracies[0],
            "splits": len(counts), "mean_accuracy": accuracies.mean(),
            "sample_sd_accuracy": accuracies.std(ddof=1) if len(counts) > 1 else float("nan"),
            "minimum_accuracy": accuracies.min(), "maximum_accuracy": accuracies.max(),
        })
    return summaries


def write_confusion_table(path, confusions, classes):
    rows = []
    for name, matrix in confusions.items():
        for subject, counts in zip(classes, matrix):
            rows.append({
                "method": name, "true_subject": subject,
                **{f"predicted_{code}": count for code, count in zip(classes, counts)},
            })
    write_csv(path, rows)


def run_face_comparison(
    anchors=ANCHORS, training_per_subject=TRAINING_PER_SUBJECT,
    repeats=SPLITS, seed=FIRST_SEED,
):
    """Align faces, compare the models, and save aggregate results."""
    if repeats < 1:
        raise ValueError("Run at least one split.")
    faces = read_faces(anchors)
    subjects = np.array([face.subject for face in faces])
    classes = np.unique(subjects)
    if training_per_subject * len(classes) < 21:
        minimum = 20 // len(classes) + 1
        raise ValueError(f"PCA with 20 features needs at least {minimum} training images per subject.")

    images = np.stack([np.asarray(align_face(face), dtype=np.float64) for face in faces]) / 255.0
    face_pixels = images.reshape(len(images), -1)
    correct_counts = {}
    first_confusions = {}
    for split_seed in range(seed, seed + repeats):
        train, test = split_indices(subjects, training_per_subject, split_seed)
        training_subjects, test_subjects = subjects[train], subjects[test]
        training_faces = face_pixels[train]
        # Use the same training average to center both sets of faces.
        average_face = training_faces.mean(axis=0)
        centered_train = training_faces - average_face
        centered_test = face_pixels[test] - average_face
        bases = feature_bases(centered_train, training_subjects)

        first_split = split_seed == seed
        if first_split:
            first_bases = bases
            test_images = len(test)

        for name, basis in bases.items():
            predicted = nearest_subjects(
                centered_train @ basis, centered_test @ basis, training_subjects
            )
            correct = int(np.count_nonzero(predicted == test_subjects))
            correct_counts.setdefault(name, []).append(correct)
            if first_split:
                first_confusions[name] = confusion_counts(test_subjects, predicted, classes)

    summaries = summarize_splits(correct_counts, first_bases, test_images, seed)
    write_csv(CSV_DIR / "face_summary.csv", summaries)
    write_confusion_table(CSV_DIR / "face_confusions.csv", first_confusions, classes)
    alignment_figure(faces, images, GRAPH_DIR)
    basis_figure(first_bases, GRAPH_DIR)
    confusion_figure(first_confusions, classes, GRAPH_DIR)
    repeat_figure(correct_counts, test_images, GRAPH_DIR)

    print(f"{'Method':<16} {'Primary':>10} {'Mean':>10} {'Sample SD':>11}")
    for row in summaries:
        spread = f"{row['sample_sd_accuracy']:>10.2%}" if repeats > 1 else " undefined"
        print(f"{row['method']:<16} {row['primary_accuracy']:>10.2%}"
              f" {row['mean_accuracy']:>9.2%} {spread}")


# Manual eye marking
def choose_eye_points(image_path, label):
    with Image.open(image_path) as source:
        image = source.convert("L")
    figure, axis = plt.subplots(figsize=(5.5, 6.5))
    axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    axis.set_title(label + "\nClick image-left eye, then image-right eye")
    figure.tight_layout()
    try:
        while True:
            points = plt.ginput(2, timeout=0)
            if len(points) != 2:
                return None
            (left_x, left_y), (right_x, right_y) = points
            if not (
                0 <= left_x < right_x <= image.width - 1
                and 0 <= left_y <= image.height - 1
                and 0 <= right_y <= image.height - 1
            ):
                print("Choose two points inside the image in left-to-right order.")
                continue
            markers, = axis.plot([left_x, right_x], [left_y, right_y], "+-", color="lime")
            figure.canvas.draw_idle()
            plt.pause(0.1)
            if input("Keep these points? [Enter=yes, r=retry] ").strip().lower() != "r":
                return {
                    "left_x": round(left_x, 2), "left_y": round(left_y, 2),
                    "right_x": round(right_x, 2), "right_y": round(right_y, 2),
                }
            markers.remove()
            figure.canvas.draw_idle()
    finally:
        plt.close(figure)


def annotate_eyes():
    from matplotlib.backends.registry import backend_registry

    if NEW_ANCHORS.exists():
        raise FileExistsError(f"{NEW_ANCHORS} already exists. Choose a fresh output filename.")
    _, graphical_framework = backend_registry.resolve_backend(plt.get_backend())
    if graphical_framework is None:
        raise RuntimeError("Eye annotation needs a desktop Matplotlib backend such as Tk or Qt.")

    with SUPPLIED_ANCHORS.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The supplied anchor CSV has no images.")

    with plt.ion():
        for number, row in enumerate(rows, 1):
            label = f"{number}/{len(rows)}   {row['image']}"
            points = choose_eye_points(SUPPLIED_ANCHORS.parent / row["image"], label)
            if points is None:
                print("Stopped before saving the new anchors.")
                return
            row.update(points)
    write_csv(NEW_ANCHORS, rows, mode="x")
    print(f"Saved {len(rows)} eye pairs to {NEW_ANCHORS}")


def main():
    if ANNOTATE_EYES:
        try:
            annotate_eyes()
        except (RuntimeError, FileExistsError) as error:
            raise SystemExit(str(error)) from error
        return

    plt.switch_backend("Agg")
    CSV_DIR.mkdir(parents=True, exist_ok=True)
    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    run_face_comparison()
    print(f"Saved tables and graphs in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
