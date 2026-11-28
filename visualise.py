import argparse
import copy
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np



def flatten(values):
    return np.asarray(values, dtype=float).reshape(-1)

def write_json(log, folder, name):
    with (folder / name).open("w", encoding="utf-8") as file:
        json.dump(log, file, indent=2)
        file.write("\n")


def summarise_statistic(nums):
    return {
        "mean": np.mean(nums),
        "var": np.var(nums)
    }

def _summarise_optional(values):
    """Summarise a list that may contain None; returns None if nothing to summarise."""
    present = [v for v in values if v is not None]
    return summarise_statistic(present) if present else None


def _summarise_model(models):
    """models: list of {"slope": ..., "intercept": ...} or None entries."""
    present = [m for m in models if m is not None]
    if not present:
        return None
    return {
        "slope": summarise_statistic([m["slope"] for m in present]),
        "intercept": summarise_statistic([m["intercept"] for m in present]),
    }


def summarise_direction(trials, direction):
    results = [t["results"][direction] for t in trials]
    return {
        "expected_reject": results[0]["expected_reject"],
        "rejection_rate": summarise_statistic([r["rejected_null"] for r in results]),
        "correct": summarise_statistic([r["correct"] for r in results]),
        "p_null": summarise_statistic([r["p_null"] for r in results]),
        "p_alt": _summarise_optional([r["p_alt"] for r in results]),
        "model_null": _summarise_model([r["model_null"] for r in results]),
        "model_alt": _summarise_model([r["model_alt"] for r in results]),
    }


def summarise_log(log, folder_path):
    summary = copy.deepcopy(log)  # don't destroy the caller's log
    for setting in summary["settings"]:
        trials = setting.pop("trials")
        setting["results"] = {
            direction: summarise_direction(trials, direction)
            for direction in ("x->y", "y->x")
        }

    write_json(summary, folder_path, "summary.json")
    return summary


def fitted_parameter(model, name):
    values = flatten(model[name])
    if values.size != 1:
        raise ValueError(f"Expected one {name} value, got {values.size}")
    return float(values[0])

def plot_regression(
        ax, 
        xs, ys, 
        xf, yf,
        xy_slope, xy_intercept, 
        yx_slope, yx_intercept,
        real_slope, real_intercept, 
        yx_direction
    ):

    pad_x = 0.05 * (xs.max() - xs.min() or 1.0)
    minx = min(xf[0] if xf is not None else float('inf'), xs.min()) - pad_x
    maxx = max(xf[0] if xf is not None else -float('inf'), xs.max()) + pad_x
    x_line = np.linspace(minx, maxx, 200)

    ax.scatter(xs, ys, s=10, alpha=0.4, color="gray", label="data")
    if xf is not None and yf is not None:
        ax.scatter(xf, yf, s=30, color="red", label="intervention", marker="*", zorder=10)


    label = "x->y" if not yx_direction else "y->x"
    ax.plot(x_line, xy_slope * x_line + xy_intercept, linewidth=2, label=f"null fit ({label})", linestyle="--")

    ax.plot(x_line, real_slope * x_line + real_intercept, linewidth=2, label="real model")

    # y -> x model: x = c*y + d, inverted to y = (x - d) / c so it lives on the same axes
    label = "x->y" if yx_direction else "y->x"
    if yx_slope != 0:
        ax.plot(x_line, x_line * yx_slope + yx_intercept, linewidth=2, linestyle="--", label=f"alt fit ({label})")
    else:
        # slope 0 means x is constant, i.e. a vertical line at x = d
        ax.axvline(yx_intercept, linewidth=2, linestyle="--", label="y → x fit")

    # keep the view on the data, since steep inverted lines can blow up the y-range
    pad = 0.05 * (ys.max() - ys.min() or 1.0)
    ax.set_ylim(min(ys.min(), yf[0] if yf is not None else float('inf')) - pad, max(yf[0] if yf is not None else -float('inf'), ys.max()) + pad)
    ax.set_xlim(minx, maxx)

    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()


import numpy as np
from scipy.stats import gaussian_kde, norm


def plot_residuals(ax, xs, ys, slope, intercept, name, pval=None, color="tab:blue", kde=False):
    xs = np.asarray(xs).ravel()
    ys = np.asarray(ys).ravel()
    # sklearn's coef_ / intercept_ may be arrays, so reduce them to scalars
    slope = float(np.ravel(slope)[0])
    intercept = float(np.ravel(intercept)[0])

    residuals = (slope * xs + intercept - ys)

    # histogram normalized so its area is 1, i.e. an empirical density
    ax.hist(residuals, bins="auto", density=True,
            color=color, alpha=0.35, edgecolor="white", linewidth=0.5)

    grid = np.linspace(residuals.min(), residuals.max(), 300)

    # smooth density estimate of the residuals
    if residuals.std() > 0 and kde:
        ax.plot(grid, gaussian_kde(residuals)(grid),
                color=color, linewidth=2, label="KDE")

    ax.axvline(0, color="gray", linewidth=0.8, alpha=0.7)  # zero-residual reference

    mu, sigma = residuals.mean(), residuals.std()
    
    textstr = '\n'.join((
        r'$\mu=%.2f$' % (mu, ),
        r'$\sigma=%.2f$' % (sigma, )))

    if pval:
        textstr += "\n" + r"p-value=%.3f" % (pval, )

    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=14,
        verticalalignment='top')

    ax.set_title(name, fontsize=11)
    ax.set_xlabel("residual")
    ax.set_ylabel("density")
    ax.set_yticks([])  # absolute density values rarely matter here
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(frameon=False, fontsize=8)

def plot_trial(xs, ys, xf, yf, xy_slope, xy_intercept, yx_slope, yx_intercept,
               real_slope, real_intercept,
               p_null, p_alt,
               output_folder, kde, yx_direction, filename="trial.png"):
    xs = np.asarray(xs).ravel()
    ys = np.asarray(ys).ravel()

    # sklearn's coef_ / intercept_ may be arrays, so reduce them to scalars
    xy_slope, xy_intercept = float(np.ravel(xy_slope)[0]), float(np.ravel(xy_intercept)[0])
    yx_slope, yx_intercept = float(np.ravel(yx_slope)[0]), float(np.ravel(yx_intercept)[0])

    fig, ax = plt.subplots(nrows=2, ncols=2, figsize=(11, 11))
    plot_regression(ax[0, 0], xs, ys, xf, yf, xy_slope, xy_intercept, yx_slope, yx_intercept, real_slope, real_intercept, yx_direction)
    plot_residuals(ax[0, 1], xs, ys, real_slope, real_intercept, "Real residuals", kde=kde)
    plot_residuals(ax[1, 0], xs, ys, xy_slope, xy_intercept, "null residuals", p_null, kde=kde)
    plot_residuals(ax[1, 1], xs, ys, yx_slope, yx_intercept, "alt residuals", p_alt, kde=kde)

    output_folder = Path(output_folder)
    output_folder.mkdir(parents=True, exist_ok=True)
    path = output_folder / filename
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)  # avoids piling up open figures when called in a loop
    return path

def model_params(model, yx_direction):
    if yx_direction:
        a = model["slope"]
        b = model["intercept"]
        a = np.asarray(a)
        b = np.asarray(b)
        return 1 / a, -b / a
            
    return model["slope"], model["intercept"]

def visualise(log, folder, yx_direction, kde, max_per_class=10):
    folder = Path(folder)
    
    output_root = folder / "plots"
    created = 0

    real_slope = log["meta"]["causal_model"]["slope"]
    real_intercept = log["meta"]["causal_model"]["intercept"]

    for setting in log["settings"]:
        setting_name = f"{setting['x_distribution']}_{setting['noise_distribution']}"
        setting_folder = output_root / setting_name

        correct = 0
        incorrect = 0

        for trial in setting["trials"]:
            if correct >= max_per_class and incorrect >= max_per_class:
                break

            result = trial["results"]["x->y"]
            if yx_direction:
                result = trial["results"]["y->x"]

            if result["correct"]:
                if correct >= max_per_class:
                    continue
                correct += 1
                label = "correct"
            else:
                if incorrect >= max_per_class:
                    continue
                incorrect += 1
                label = "incorrect"

            null_slope, null_intercept = model_params(result["model_null"], yx_direction)
            alt_slope, alt_intercept = model_params(result["model_alt"], not yx_direction)

            data = trial["data"]
            plot_trial(
                data["x"], data["y"],
                data.get("x_f"), data.get("y_f"),
                null_slope, null_intercept,
                alt_slope, alt_intercept,
                real_slope, real_intercept,
                result["p_null"], result["p_alt"],
                setting_folder, kde, yx_direction,
                filename=f"{label}_trial_{trial['trial']}.png",
            )
            created += 1

    print(f"Created {created} plots in {output_root}")

            


def plot_algorithm_comparison(results_root):
    results_root = Path(results_root)
    algorithms = {}

    for log_path in sorted(results_root.glob("*/log.json")):
        with log_path.open("r", encoding="utf-8") as log_file:
            log = json.load(log_file)

        trials = log.get("trials", {})
        if not isinstance(trials, dict):
            continue

        algorithm_results = {}
        for key, value in trials.items():
            distribution_name = re.sub(r"\s+sucess$", "", str(key))
            algorithm_results[distribution_name] = float(value)

        if algorithm_results:
            algorithms[log_path.parent.name] = algorithm_results

    if not algorithms:
        print("No trial results found to compare")
        return

    json_output_path = results_root / "algorithm_comparison.json"
    with json_output_path.open("w", encoding="utf-8") as json_file:
        json.dump(algorithms, json_file, indent=2)
        json_file.write("\n")
    print(f"Created extracted trial results at {json_output_path}")

    distribution_names = sorted({name for values in algorithms.values() for name in values})
    algorithm_names = sorted(algorithms)

    fig, ax = plt.subplots(figsize=(11, 7))
    x = np.arange(len(distribution_names))
    width = 0.8 / len(algorithm_names)

    for index, algorithm_name in enumerate(algorithm_names):
        scores = [algorithms[algorithm_name].get(name, 0.0) for name in distribution_names]
        offset = (index - (len(algorithm_names) - 1) / 2) * width
        ax.bar(x + offset, scores, width, label=algorithm_name)

    ax.set_xlabel("Distribution")
    ax.set_ylabel("Success rate")
    ax.set_title("Algorithm comparison")
    ax.set_xticks(x)
    ax.set_xticklabels(distribution_names, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(title="Algorithm")
    fig.tight_layout()

    output_path = results_root / "algorithm_comparison.png"
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    print(f"Created algorithm comparison bar diagram at {output_path}")

def read_log(folder):
    folder_path = Path(folder)
    if folder_path.is_file():
        log_path = folder_path
    else:
        if not folder_path.exists():
            folder_path = Path("results") / folder
        log_path = folder_path if folder_path.name == "log.json" else folder_path / "log.json"

    log_path = Path(log_path)
    
    with log_path.open("r", encoding="utf-8") as log_file:
        log = json.load(log_file)

    return log, folder_path
        
def main():
    parser = argparse.ArgumentParser(description="Plot benchmark trials for one or more result folders")
    parser.add_argument(
        "folders",
        nargs="*",
        help="Folder names under results/, or paths to result folders or log.json files",
    )
    parser.add_argument(
        "--alt_correct",
        action="store_true",
        help="Visualize the algorithm in the setting where the alternative hypothesis is correct. The null has to be rejected in order for the correct causal order to be discovered.",
    )
    parser.add_argument(
        "--kde",
        action="store_true",
        help="Plot the distributions of the residuals using kernel density estimation (KDE).",
    )
    args = parser.parse_args()

    folders = args.folders
    for folder in folders:
        log, folder_path = read_log(folder)
        if args.alt_correct:
            folder += "_alt_correct"
        else:
            folder += "_null_correct"
        visualise(log, folder, args.alt_correct, args.kde)
        summarise_log(log, folder_path)
    # plot_algorithm_comparison(Path("results"))


if __name__ == "__main__":
    main()
 