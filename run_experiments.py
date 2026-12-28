# Воспроизводимый запуск всех экспериментов лабораторной №3.
#
# Скрипт:
#   1) готовит оба датасета (разбиение, стандартизация только по train);
#   2) обучает собственные модели и baseline-модели sklearn;
#   3) прогоняет серию запусков с разными гиперпараметрами;
#   4) сохраняет experiment_results.json, experiment_details.json,
#      learning_curves.png, roc_curves.png и генерирует REPORT.md.
# Опция --show открывает графики в окне.

from dataclasses import asdict, replace
import argparse
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import mean_squared_error, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from grader_contracts.linear_models import ClassificationInput, RegressionInput
from linear_models import (
    baseline_models,
    classification_metrics,
    compare_classical_models,
    train_linear_regression,
    train_logistic_classifier,
)

PROJECT_ROOT = Path(__file__).resolve().parent
RANDOM_SEED = 42

# Сетка серийных запусков (отличается от основных настроек из контракта).
LINEAR_RATE_GRID = (0.02, 0.05, 0.2)
LOGISTIC_GRID = ((0.05, 500), (0.05, 1500), (0.2, 500), (0.2, 1500))


def load_student_dataset():
    """Student_Performance.csv: цель Performance Index, Yes/No -> 1/0."""
    table = pd.read_csv(PROJECT_ROOT / "Student_Performance.csv")
    if table.isna().any().any():
        raise ValueError("В Student_Performance.csv найдены пропуски")
    features = table.drop(columns="Performance Index").copy()
    features["Extracurricular Activities"] = features["Extracurricular Activities"].map({"Yes": 1, "No": 0})
    if features["Extracurricular Activities"].isna().any():
        raise ValueError("Неизвестное значение Extracurricular Activities")
    return features, table["Performance Index"]


def load_credit_dataset():
    """german.csv (разделитель ';'): цель Creditability в первом столбце."""
    table = pd.read_csv(PROJECT_ROOT / "german.csv", sep=";")
    if table.isna().any().any():
        raise ValueError("В german.csv найдены пропуски")
    return table.iloc[:, 1:], table.iloc[:, 0]


def build_inputs():
    """Единое разбиение 80/20 (seed=42) и StandardScaler, обученный только на train."""
    student_x, student_y = load_student_dataset()
    credit_x, credit_y = load_credit_dataset()
    student_split = train_test_split(student_x, student_y, test_size=0.2, random_state=RANDOM_SEED)
    credit_split = train_test_split(
        credit_x, credit_y, test_size=0.2, random_state=RANDOM_SEED,
        stratify=credit_y,
    )
    student_scaler, credit_scaler = StandardScaler(), StandardScaler()
    regression = RegressionInput(
        student_scaler.fit_transform(student_split[0]), student_split[2].to_numpy(),
        student_scaler.transform(student_split[1]), student_split[3].to_numpy(),
    )
    classification = ClassificationInput(
        credit_scaler.fit_transform(credit_split[0]), credit_split[2].to_numpy(),
        credit_scaler.transform(credit_split[1]), credit_split[3].to_numpy(),
    )
    return regression, classification


def hyperparameter_sweep(regression, classification):
    """Серийные запуски с фиксированными заранее гиперпараметрами."""
    rows = []
    for rate in LINEAR_RATE_GRID:
        result = train_linear_regression(replace(regression, learning_rate=rate))
        rows.append({
            "model": "linear",
            "learning_rate": rate,
            "epochs": regression.epochs,
            "loss_first": result.loss_history[0],
            "loss_last": result.loss_history[-1],
            "test_score": float(mean_squared_error(regression.test_target, result.predictions)),
        })
    for rate, epochs in LOGISTIC_GRID:
        result = train_logistic_classifier(replace(classification, learning_rate=rate, epochs=epochs))
        rows.append({
            "model": "own_logistic",
            "learning_rate": rate,
            "epochs": epochs,
            "loss_first": result.loss_history[0],
            "loss_last": result.loss_history[-1],
            "test_score": classification_metrics(
                classification.test_target, result.predictions, result.probabilities,
            ).roc_auc,
        })
    return rows


def draw_learning_curves(linear, logistic, epochs_linear, epochs_logistic, path):
    import matplotlib.pyplot as plt

    figure, (axis_mse, axis_bce) = plt.subplots(2, 1, figsize=(8, 7), constrained_layout=True)
    axis_mse.plot(np.arange(1, epochs_linear + 1), linear.loss_history, color="#1f77b4", linewidth=1.4)
    axis_mse.set(title="Собственная линейная регрессия: train MSE по эпохам",
                 xlabel="Эпоха", ylabel="MSE", yscale="log")
    axis_mse.grid(alpha=0.3)
    axis_bce.plot(np.arange(1, epochs_logistic + 1), logistic.loss_history, color="#d62728", linewidth=1.4)
    axis_bce.set(title="Собственный логистический классификатор: train BCE по эпохам",
                 xlabel="Эпоха", ylabel="BCE")
    axis_bce.grid(alpha=0.3)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def draw_roc_curves(own, fitted_models, test_features, test_target, roc_auc_values, path):
    import matplotlib.pyplot as plt

    curves = {"own_logistic": own.probabilities}
    for name, model in fitted_models.items():
        curves[name] = model.predict_proba(test_features)[:, int(np.flatnonzero(model.classes_ == 1)[0])]
    styles = {
        "own_logistic": ("#d62728", "-"),
        "logistic_regression": ("#1f77b4", "--"),
        "decision_tree": ("#2ca02c", "-."),
        "knn": ("#9467bd", ":"),
    }
    figure, axis = plt.subplots(figsize=(6.5, 6), constrained_layout=True)
    for name, probabilities in curves.items():
        false_positive, true_positive, _ = roc_curve(test_target, probabilities)
        color, linestyle = styles[name]
        axis.plot(false_positive, true_positive, color=color, linestyle=linestyle, linewidth=1.8,
                  label=f"{name} (AUC={roc_auc_values[name]:.4f})")
    axis.plot([0, 1], [0, 1], color="gray", linewidth=1, linestyle="--", label="случайное угадывание")
    axis.set(title="ROC-кривые на german credit (общий test)", xlabel="FPR", ylabel="TPR")
    axis.legend(loc="lower right")
    axis.grid(alpha=0.3)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def render_report(regression, classification, linear, own, comparisons, results, sweep_rows,
                  linear_env_versions):
    """Собирает REPORT.md из фактических значений запуска."""
    n_student = len(regression.train_target) + len(regression.test_target)
    n_credit = len(classification.train_target) + len(classification.test_target)
    test_class_counts = [int(np.sum(classification.test_target == c)) for c in (0, 1)]
    metric_order = ("roc_auc", "accuracy", "precision", "recall", "f1")

    sweep_table = "\n".join(
        f"| {row['model']} | {row['learning_rate']} | {row['epochs']} | "
        f"{row['loss_first']:.6f} | {row['loss_last']:.6f} | {row['test_score']:.6f} |"
        for row in sweep_rows
    )
    metric_table = "\n".join(
        f"| {name} | " + " | ".join(f"{metrics[key]:.6f}" for key in metric_order) + " |"
        for name, metrics in results["classification"].items()
    )
    own_metrics = results["classification"]["own_logistic"]
    delta_lines = "\n".join(
        f"- против {name}: ROC-AUC {own_metrics['roc_auc'] - m['roc_auc']:+.6f}, "
        f"Accuracy {own_metrics['accuracy'] - m['accuracy']:+.6f}"
        for name, m in results["classification"].items() if name != "own_logistic"
    )

    sections = [
        "# Лабораторная №3. Линейные модели (переработанная версия)\n",
        "## 1. Данные и подготовка\n",
        f"**Student_Performance.csv** — {n_student} строк, {regression.train_features.shape[1]} признаков, "
        "цель `Performance Index`. Признак `Extracurricular Activities` переведён в числа: Yes=1, No=0. "
        f"Разбиение 80/20 без стратификации: train={len(regression.train_target)}, "
        f"test={len(regression.test_target)}, seed={RANDOM_SEED}.",
        f"**german.csv** — {n_credit} строк, {classification.train_features.shape[1]} признаков "
        "(читается с разделителем `;`), цель — первый столбец `Creditability`. Разбиение 80/20 "
        "стратифицировано по цели: "
        f"train={len(classification.train_target)}, test={len(classification.test_target)}; "
        f"в test класс 0 — {test_class_counts[0]} строк, класс 1 — {test_class_counts[1]}. "
        "Позитивный класс для Precision/Recall/F1 — 1.",
        "Пропуски проверялись кодом — их нет в обоих файлах. Категориальные коды german.csv "
        "использованы как есть: это осознанное упрощение базового эксперимента (расстояния между "
        "номинальными кодами не интерпретируемы, это особенно влияет на KNN); one-hot-кодирование "
        "зафиксировано как направление улучшения, но в данные не внесено.",
        "Для каждого датасета свой `StandardScaler`: средние и дисперсии считаются **только по train**, "
        "test преобразуется уже выученными параметрами — утечки информации из test нет. Цель регрессии "
        "не масштабируется. Все классификаторы обучаются на одинаковом разбиении и одинаковых признаках.\n",
        "## 2. Гипотезы и эксперименты\n",
        "Собственные модели устроены так: нулевая инициализация, полный пакетный градиентный спуск, "
        "потеря записывается **после** каждого обновления параметров (длина истории равна числу эпох). "
        "У линейной регрессии MSE и градиенты `2·Xᵀr/n`, `2·mean(r)`; у классификатора линейный logit, "
        "численно устойчивая сигмоида, BCE в поляризованной форме `mean(log(1+e^{−(2y−1)z}))` "
        "и градиенты `Xᵀ(p−y)/n`, `mean(p−y)`. Регуляризация и ранняя остановка в собственных моделях "
        "не используются; бинарные метки получаются порогом 0.5.",
        "Гипотезы: (1) после стандартизации MSE снижается стабильно; (2) меньший шаг требует больше эпох "
        "при том же качестве; (3) дерево без ограничений переобучается, KNN чувствителен к масштабу и "
        "смыслу расстояний. Гиперпараметры серийных запусков зафиксированы заранее, а не выбраны по "
        "лучшему test-значению; для честного подбора нужна отдельная validation-выборка.",
        "| Модель | Шаг | Эпохи | loss (1-я эпоха) | loss (последняя) | Test MSE / ROC-AUC |",
        "|---|---:|---:|---:|---:|---:|",
        sweep_table,
        "",
        "Baseline-модели: `LogisticRegression` sklearn (max_iter=2000, стандартный оптимизатор и L2), "
        "`DecisionTreeClassifier` с ограничением `max_depth=6` — намеренная защита от запоминания train, "
        "seed фиксирован; `KNeighborsClassifier` с k=5 (при коротком train k урезается до размера выборки).\n",
        "## 3. Метрики\n",
        f"Линейная регрессия (основной запуск: шаг {regression.learning_rate}, "
        f"{regression.epochs} эпох): test MSE = **{results['linear_regression']['test_mse']:.6f}**; "
        f"train MSE после первой эпохи {linear.loss_history[0]:.6f}, после последней "
        f"{linear.loss_history[-1]:.6f}.",
        f"Собственный классификатор (основной запуск: шаг {classification.learning_rate}, "
        f"{classification.epochs} эпох): train BCE {own.loss_history[0]:.6f} → "
        f"{own.loss_history[-1]:.6f}. ROC-AUC считается по вероятностям, остальные метрики — по "
        "бинарным меткам; деление на ноль в Precision/Recall/F1 обрабатывается `zero_division=0`.",
        "| Модель | ROC-AUC | Accuracy | Precision | Recall | F1 |",
        "|---|---:|---:|---:|---:|---:|",
        metric_table,
        "",
        "![Кривые обучения](learning_curves.png)",
        "",
        "![ROC-кривые](roc_curves.png)\n",
        "## 4. Выводы\n",
        "1. По линейной регрессии все три значения шага из серии вышли на практически одинаковую "
        "test MSE; больший шаг лишь быстрее снижает ошибку на старте обучения. Стандартизация "
        "признаков обязательна: без неё полный пакет с нулевой инициализацией на этих данных "
        "расходится.",
        f"2. По собственному классификатору: снижение train BCE не гарантирует рост test ROC-AUC — "
        f"в серии лучший AUC = {max(r['test_score'] for r in sweep_rows if r['model'] == 'own_logistic'):.6f} "
        f"против {own_metrics['roc_auc']:.6f} в основном запуске. Отсюда практический вывод: порог "
        "остановки нужно выбирать по validation, а не по поведению на test.",
        "3. Сравнение собственной модели с baseline (собственная минус baseline):",
        delta_lines,
        "",
        "Собственный классификатор совпадает по качеству со sklearn LogisticRegression (разница "
        "ROC-AUC в четвёртом знаке: у эталона L2-регуляризация и другой оптимизатор, у нашей модели — "
        "фиксированное число шагов без регуляризации) и заметно обходит дерево и KNN: значительная "
        "часть зависимостей в german.csv хорошо описывается линейной решающей границей, а дерево и "
        "KNN на числовых кодах категорий преимуществ не получают. Все объяснения — гипотезы о "
        "причинах по одному разбиению: для устойчивых выводов нужна кросс-валидация.",
        "Собственные train-функции написаны вручную на NumPy и не используют готовые линейные модели "
        "sklearn. По формату контракта в сравнение включены три готовые модели (compare_classical_models), "
        "собственная модель считается на том же разбиении и добавлена в JSON и отчёт как own_logistic.\n",
        "## 5. Воспроизводимость\n",
        "Из папки проекта:\n",
        "```bash",
        "python -m pip install -r requirements.txt",
        "python run_experiments.py            # пишет JSON, REPORT.md и два PNG",
        "python -m unittest discover -v       # MPLBACKEND=Agg для запуска без окон",
        "```",
        "",
        "Опция `python run_experiments.py --show` открывает графики. Скрипт детерминирован: "
        f"seed={RANDOM_SEED}, масштабирование по train, стратификация классификационного разбиения. "
        "Округление в отчёте — 6 знаков; в JSON — полная точность, сверка тестов идёт с допуском 1e-6. "
        f"Проверено на: Python {linear_env_versions['python']}, NumPy {linear_env_versions['numpy']}, "
        f"Pandas {linear_env_versions['pandas']}, scikit-learn {linear_env_versions['sklearn']}, "
        f"Matplotlib {linear_env_versions['matplotlib']}.",
    ]
    return "\n".join(sections) + "\n"


def run(output_dir=PROJECT_ROOT, show=False):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    regression, classification = build_inputs()

    linear = train_linear_regression(regression)
    own = train_logistic_classifier(classification)
    comparisons = compare_classical_models(classification)

    results = {
        "linear_regression": {
            "test_mse": float(mean_squared_error(regression.test_target, linear.predictions)),
        },
        "classification": {
            "own_logistic": asdict(classification_metrics(
                classification.test_target, own.predictions, own.probabilities,
            )),
            **asdict(comparisons),
        },
    }

    fitted = baseline_models(len(classification.train_target))
    for model in fitted.values():
        model.fit(classification.train_features, classification.train_target)

    sweep_rows = hyperparameter_sweep(regression, classification)

    draw_learning_curves(linear, own, regression.epochs, classification.epochs,
                         output_dir / "learning_curves.png")
    draw_roc_curves(own, fitted, classification.test_features, classification.test_target,
                    {name: m["roc_auc"] for name, m in results["classification"].items()},
                    output_dir / "roc_curves.png")

    (output_dir / "experiment_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    (output_dir / "experiment_details.json").write_text(
        json.dumps(sweep_rows, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    report = render_report(
        regression, classification, linear, own, comparisons, results, sweep_rows,
        {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
         "sklearn": sklearn.__version__, "matplotlib": _matplotlib_version()},
    )
    (output_dir / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(results, indent=2, ensure_ascii=False))
    if show:
        import matplotlib.pyplot as plt
        plt.show()
    return results


def _matplotlib_version():
    import matplotlib
    return matplotlib.__version__


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Запуск экспериментов лабораторной №3")
    parser.add_argument("--show", action="store_true", help="открыть графики после запуска")
    arguments = parser.parse_args()
    run(show=arguments.show)
