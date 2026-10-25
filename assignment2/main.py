"""Assignment 2: load MNIST, train, evaluate, and export figures/results.

Run from the workspace root: python assignment2/main.py
No development history, saved model, or previous result is needed to run this.
"""
from pathlib import Path
import argparse
import csv
import gzip
import hashlib
import json
import platform
import struct
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
from naive_bayes import NaiveBayesClassifier
from bayes_net import (BayesNetClassifier, extract_features, normalize_images,
                       FEATURE_PARENTS, FEATURE_NAMES, FEATURE_EDGES,
                       _continuous_features)

ROOT = Path(__file__).resolve().parent
MNIST_FILES = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
               "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")


def resolve_data_dir(data_dir=None):
    """Find course data relative to this file, independent of working directory.

    An explicit --data-dir follows normal CLI rules: relative to the current
    working directory. No machine-specific paths or downloads are used.
    """
    candidates = ([Path(data_dir).expanduser().resolve()] if data_dir is not None
                  else [ROOT.parent/'assignment2-data'/'mnist',
                        ROOT/'assignment2-data'/'mnist'])
    for candidate in candidates:
        if all((candidate/name).is_file() for name in MNIST_FILES):
            return candidate
    searched = '\n'.join(f'  {path}' for path in candidates)
    raise FileNotFoundError(
        'MNIST data not found or incomplete. Expected all four *-ubyte.gz files.\n'
        f'Searched:\n{searched}\n'
        'Place assignment2-data/mnist beside assignment2/, or pass '
        '--data-dir PATH_TO_MNIST (relative to the current working directory).')

def read_idx(path):
    with gzip.open(path, "rb") as f:
        zero, kind, ndim = struct.unpack(">HBB", f.read(4))
        if zero != 0 or kind != 8 or ndim not in (1, 3):
            raise ValueError(f"Invalid unsigned-byte MNIST IDX header: {path}")
        shape = struct.unpack(">" + "I" * ndim, f.read(4 * ndim))
        data = f.read()
    if len(data) != int(np.prod(shape)):
        raise ValueError(f"IDX data size mismatch: {path}")
    return np.frombuffer(data, dtype=np.uint8).reshape(shape)

def load_data(data_dir):
    names = MNIST_FILES
    arrays = [read_idx(data_dir / name) for name in names]
    expected = ((60000, 28, 28), (60000,), (10000, 28, 28), (10000,))
    for array, shape in zip(arrays, expected):
        if array.shape != shape:
            raise ValueError(f"Expected {shape}; received {array.shape}")
    hashes = {name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest() for name in names}
    return arrays, hashes

def evaluate(y, predicted):
    """Rows=true, columns=predicted. Undefined precision/recall is set to 0."""
    cm = np.bincount(10 * y.astype(int) + predicted.astype(int), minlength=100).reshape(10, 10)
    tp = cm.diagonal().astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros(10), where=cm.sum(axis=0) > 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros(10), where=cm.sum(axis=1) > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(10), where=(precision + recall) > 0)
    return dict(accuracy=float(tp.sum() / cm.sum()), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), macro_f1=float(f1.mean()),
                confusion_matrix=cm.tolist(), per_class_precision=precision.tolist(),
                per_class_recall=recall.tolist(), per_class_f1=f1.tolist(),
                errors=int(cm.sum() - tp.sum()))

def confusion_figure(cm, title, path):
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(cm, cmap="Blues")
    for r in range(10):
        for c in range(10):
            ax.text(c, r, str(cm[r, c]), ha="center", va="center", fontsize=8,
                    color="white" if cm[r, c] > cm.max() * .55 else "#17243a")
    ax.set(xticks=range(10), yticks=range(10), xlabel="Predicted digit",
           ylabel="True digit", title=title)
    fig.colorbar(im, ax=ax, shrink=.8, label="Number of test images")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)

def examples_figure(images, y, predictions, path):
    fig, axes = plt.subplots(2, 6, figsize=(13.5, 5.4))
    records = {}
    for row, (name, pred) in enumerate(predictions.items()):
        selected, seen = [], set()
        for idx in np.flatnonzero(pred != y):
            pair = (int(y[idx]), int(pred[idx]))
            if pair not in seen:
                selected.append(int(idx))
                seen.add(pair)
            if len(selected) == 6:
                break
        records[name] = [dict(index=i, true=int(y[i]), predicted=int(pred[i])) for i in selected]
        for col, ax in enumerate(axes[row]):
            if col < len(selected):
                i = selected[col]
                ax.imshow(images[i], cmap="gray", vmin=0, vmax=255)
                ax.set_title(f"#{i}: true {y[i]}, pred {pred[i]}", fontsize=10)
            ax.axis("off")
        axes[row, 0].text(-.1, .5, name, rotation=90, transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=11)
    fig.suptitle("Misclassified test images (zero-based indices; six distinct error types per model)")
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)
    return records

def top_pairs(cm, n=5):
    pairs = [(int(cm[a, b] + cm[b, a]), a, b) for a in range(10) for b in range(a + 1, 10)]
    return sorted(pairs, reverse=True)[:n]


def network_figure(path):
    keep = [0, 1, 2, 3, 4, 6, 7, 9, 10, 11]
    positions = {'Y': (5.2, 8.6), 0: (-1, 6.8), 1: (-1, 4.8)}
    for i, original in enumerate(keep, 2):
        positions[i] = (1.5+2.9*(original//3), 6.8-1.7*(original%3))
    fig, ax = plt.subplots(figsize=(14, 7.5))
    boxes = {}
    for i, (x, y) in positions.items():
        if i == 'Y':
            label = 'Y: digit 0-9'
        elif i < 2:
            label = f'F{i+1}\nraw '+('aspect' if i == 0 else 'Euler')
        else:
            label = f'F{i+1}\nnormal {keep[i-2]%3*60} deg'
        text = ax.text(x, y, label, ha='center', va='center', fontsize=10,
            color='white' if i == 'Y' else '#173d60', zorder=4,
            bbox=dict(boxstyle='round,pad=.45', facecolor='#173d60' if i == 'Y' else '#fff0cf' if i < 2 else '#edf4fa', edgecolor='#173d60'))
        boxes[i] = text.get_bbox_patch()
    ax.set(xlim=(-2.4, 11.5), ylim=(1.6, 9.5), title='Manual Bayesian network: gray = class edges; orange = feature dependencies')
    fig.canvas.draw()
    for child, parent in enumerate(FEATURE_PARENTS):
        for source in ('Y',) if parent is None else ('Y', parent):
            is_class = source == 'Y'
            cross = positions[source][0] != positions[child][0]
            ax.add_patch(FancyArrowPatch(positions[source], positions[child], patchA=boxes[source], patchB=boxes[child],
                shrinkA=3, shrinkB=3, arrowstyle='-|>', mutation_scale=11 if is_class else 17,
                lw=.8 if is_class else 2, color='#9aabb9' if is_class else '#d36d24',
                alpha=.7 if is_class else 1, zorder=1 if is_class else 2,
                connectionstyle='arc3,rad=-.16' if not is_class and cross else 'arc3'))
    ax.text(-1, 2.4, 'Original-image\nglobal shape', ha='center', fontsize=10)
    for cell in range(4):
        ax.text(1.5+2.9*cell, 2.4, f'Cell ({cell//2+1},{cell%2+1})', ha='center', fontsize=10)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def normalization_figure(X, y, path):
    indices = [np.flatnonzero(y == c)[0] for c in range(10)]
    normalized = normalize_images(X[indices])
    fig, axes = plt.subplots(2, 10, figsize=(13, 3.6))
    for c, idx in enumerate(indices):
        axes[0, c].imshow(X[idx].reshape(28, 28), cmap='gray', vmin=0, vmax=255)
        axes[0, c].set_title(f'Digit {c}', fontsize=10)
        axes[1, c].imshow(normalized[c], cmap='gray', vmin=0, vmax=1)
    for ax in axes.ravel():
        ax.axis('off')
    for row, label in ((0, 'Original'), (1, 'Normalized')):
        axes[row, 0].text(-.15, .5, label, transform=axes[row, 0].transAxes, rotation=90, va='center', ha='right')
    fig.suptitle('Geometric preprocessing (first training image of each digit)')
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def save_individual_examples(images, examples, figures):
    directory = figures/'examples'
    directory.mkdir(exist_ok=True)
    for model, items in examples.items():
        stem = 'nb' if model == 'Naive Bayes' else 'bn'
        for item in items:
            idx = item['index']
            name = f"{stem}_{idx:05d}_true{item['true']}_pred{item['predicted']}.png"
            fig, ax = plt.subplots(figsize=(2.5, 2.6))
            ax.imshow(images[idx], cmap='gray', vmin=0, vmax=255)
            ax.set_title(f"#{idx}: true {item['true']}, pred {item['predicted']}", fontsize=10)
            ax.axis('off')
            fig.tight_layout()
            fig.savefig(directory/name, dpi=150)
            plt.close(fig)
            item['image'] = f'figures/examples/{name}'
            measurement = _continuous_features(images[idx].reshape(1, 784))[0]
            item['raw_aspect'] = float(measurement[0])
            item['raw_euler'] = int(measurement[1])
            item['discrete_features'] = extract_features(images[idx].reshape(1, 784))[0].tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=None,
                        help='MNIST directory; relative paths use the current working directory. '
                             'Default: assignment2-data/mnist beside this assignment folder.')
    args = parser.parse_args()
    try:
        data_dir = resolve_data_dir(args.data_dir)
    except FileNotFoundError as error:
        parser.error(str(error))
    print(f'MNIST data: {data_dir}', flush=True)
    (train_images, y_train, test_images, y_test), hashes = load_data(data_dir)
    manifest = data_dir/'manifest.json'
    if manifest.exists():
        expected = json.loads(manifest.read_text(encoding='utf-8')).get('sha256', {})
        for name, checksum in expected.items():
            if name in hashes and hashes[name] != checksum:
                raise ValueError(f'MNIST checksum mismatch: {name}')
    X_train, X_test = train_images.reshape(-1, 784), test_images.reshape(-1, 784)
    figures, results_dir = ROOT/'figures', ROOT/'results'
    figures.mkdir(exist_ok=True)
    results_dir.mkdir(exist_ok=True)
    optimized_bn = BayesNetClassifier(alpha=1.0)
    optimized_bn.smoothing = 'ess_uniform'
    optimized_bn.equivalent_sample_size = 50.0
    models = {'Naive Bayes': NaiveBayesClassifier(alpha=1.0),
              'Bayesian Network': optimized_bn,
              'BN protocol default (Laplace)': BayesNetClassifier(alpha=1.0)}
    metrics, timings, predictions = {}, {}, {}
    for name, model in models.items():
        start = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter()-start
        start = time.perf_counter()
        prediction = model.predict(X_test)
        timings[name] = {'fit_seconds': fit_seconds, 'predict_seconds': time.perf_counter()-start}
        predictions[name] = prediction
        metrics[name] = evaluate(y_test, prediction)
        print(f"{name}: Accuracy={metrics[name]['accuracy']:.4%}, Macro F1={metrics[name]['macro_f1']:.4%}", flush=True)
    for name, stem in (('Naive Bayes', 'naive_bayes'), ('Bayesian Network', 'bayes_net'),
                       ('BN protocol default (Laplace)', 'bayes_net_protocol_default')):
        cm = np.array(metrics[name]['confusion_matrix'])
        confusion_figure(cm, name, figures/f'{stem}_confusion.png')
        np.savetxt(results_dir/f'{stem}_confusion.csv', cm, delimiter=',', fmt='%d',
                   header='predicted_'+',predicted_'.join(map(str, range(10))), comments='')
    shown = {key: predictions[key] for key in ('Naive Bayes', 'Bayesian Network')}
    examples = examples_figure(test_images, y_test, shown, figures/'misclassified.png')
    save_individual_examples(test_images, examples, figures)
    network_figure(figures/'bayesian_network.png')
    normalization_figure(X_train, y_train, figures/'preprocessing.png')
    records = dict(metrics=metrics, timings=timings, examples=examples, sha256=hashes,
        train_samples=len(y_train), test_samples=len(y_test),
        train_class_counts=np.bincount(y_train, minlength=10).tolist(),
        test_class_counts=np.bincount(y_test, minlength=10).tolist(),
        environment={'python': platform.python_version(), 'numpy': np.__version__, 'matplotlib': matplotlib.__version__},
        settings={'naive_bayes': {'alpha': 1.0, 'pixel_threshold': 128},
                  'bayes_net': {'alpha': 1.0, 'smoothing': 'ess_uniform', 'equivalent_sample_size': 50.0},
                  'protocol_default_bn': {'alpha': 1.0, 'smoothing': 'laplace'},
                  'feature_names': list(FEATURE_NAMES), 'feature_parents': list(FEATURE_PARENTS),
                  'feature_edges': FEATURE_EDGES.tolist()})
    (results_dir/'metrics.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
    (results_dir/'misclassified_examples.json').write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding='utf-8')
    np.savez_compressed(results_dir/'predictions.npz', y_true=y_test,
        naive_bayes=predictions['Naive Bayes'], bayes_net=predictions['Bayesian Network'],
        bayes_net_protocol_default=predictions['BN protocol default (Laplace)'])
    with (results_dir/'predictions.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['test_index', 'true_label', 'naive_bayes', 'bayes_net_ess50', 'bayes_net_default_laplace'])
        writer.writerows(zip(range(len(y_test)), y_test, predictions['Naive Bayes'],
                            predictions['Bayesian Network'], predictions['BN protocol default (Laplace)']))
    print('Saved complete metrics, confusion matrices, individual error images and predictions.', flush=True)


if __name__ == '__main__':
    main()
