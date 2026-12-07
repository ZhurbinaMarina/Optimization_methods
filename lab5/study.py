import os

# настройка числа потоков должна предшествовать импорту NumPy и Matplotlib
os.environ["OMP_NUM_THREADS"] = "1"

import csv
import matplotlib

# рисунки сохраняются в файлы без открытия отдельных окон
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from components import aco_r, simulated_annealing
from functions import get_function
from run import ROOT, series, summarize


# ----- настройки экспериментов (вариант 9) -----

TEST = get_function("cross_in_tray")
BUDGET = 10_000
RUNS = 30


# ----- сравнение отдельных компонентов -----

def compare_components(results_dir, image_dir):
    """ сравнивает ACO_R и SA на функции Cross-in-tray """

    baseline = series(aco_r, TEST, RUNS, BUDGET)
    annealing = series(simulated_annealing, TEST, RUNS, BUDGET)
    summary = []
    for name, records in [("ACO_R", baseline), ("SA", annealing)]:
        save_rows(results_dir / f"{name.lower()}_runs.csv", records)
        row = {"method": name, **summarize(records)}
        summary.append(row)
        print(row, flush=True)
    save_rows(results_dir / "components_summary.csv", summary)

    figure, axis = plt.subplots(figsize=(6, 4), constrained_layout=True)
    errors = [np.log10(np.maximum([r["error"] for r in rows], 1e-16))
              for rows in (baseline, annealing)]
    axis.boxplot(errors)
    axis.set_xticks([1, 2], ["ACO_R", "SA"])
    axis.axhline(np.log10(TEST.eps), color="tab:red", linestyle="--", label="Порог успеха")
    axis.set_ylabel("lg(max(e, 10⁻¹⁶))")
    axis.legend()
    figure.savefig(image_dir / "components.png", dpi=170)
    plt.close(figure)
    return baseline


# ----- чувствительность параметров ACO_R -----

def explore_sensitivity(baseline, results_dir, image_dir):
    """ исследует три параметра ACO_R по долям успехов """

    settings = {"xi": ([0.05, 0.1, 0.2, 0.3, 0.5, 0.85, 1.7], 0.85),
                "archive_size": ([3, 5, 8, 10, 20, 30, 50], 30),
                "q": ([0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0], 0.1)}

    def run_aco(**parameters):
        """ запускает серию ACO_R с измененными настройками """
        return series(aco_r, TEST, RUNS, BUDGET, method_params=parameters)
    labels = {"q": "Острота весов q", "xi": "Ширина ядер xi",
              "archive_size": "Размер архива k"}
    sensitivity = []
    all_runs = []
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), constrained_layout=True)
    for axis, (parameter, (grid, default)) in zip(axes, settings.items()):
        rates = []
        for value in grid:
            # при базовом значении используем уже выполненную серию ACO_R
            records = baseline if value == default else run_aco(**{parameter: value})
            rate = np.mean([r["success"] for r in records])
            rates.append(rate)
            sensitivity.append({"parameter": parameter, "value": value,
                                "success_rate": rate,
                                "median_f": np.median([r["f"] for r in records])})
            all_runs.extend({"parameter": parameter, "value": value, **row} for row in records)
            print(parameter, value, rate, flush=True)
        axis.plot(grid, rates, "o-")
        axis.set(xlabel=labels[parameter], ylabel="Доля успехов", ylim=(-0.05, 1.05))
        axis.grid(alpha=0.3)
    figure.savefig(image_dir / "sensitivity.png", dpi=170)
    plt.close(figure)
    save_rows(results_dir / "sensitivity.csv", sensitivity)
    save_rows(results_dir / "sensitivity_runs.csv", all_runs)


def save_rows(path, records):
    """ сохраняет измерения в CSV вместе с заголовками столбцов """

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    results_dir = ROOT / "results"
    image_dir = ROOT / "img"
    results_dir.mkdir(exist_ok=True)
    image_dir.mkdir(exist_ok=True)
    # прогрев обеих серий уже выполняется внутри series
    baseline = compare_components(results_dir, image_dir)
    explore_sensitivity(baseline, results_dir, image_dir)
    print("Измерения и рисунки самостоятельной части готовы")
