# Лабораторная №3: собственные линейные модели на пакетном градиентном спуске.
#
# Обе train-функции написаны с нуля на NumPy: готовые линейные/логистические
# модели sklearn внутри обучения не применяются. sklearn используется только
# для baseline-сравнения и для подсчёта метрик. Типы-контракты заданы в
# grader_contracts/ и не изменяются.

import numpy as np

from grader_contracts.linear_models import (
    BaselineComparisonResult,
    ClassificationInput,
    ClassificationMetrics,
    ClassificationResult,
    RegressionInput,
    RegressionResult,
)


# ---------- приведение и проверка входных данных ----------

def _as_float_matrix(values, name):
    matrix = np.asarray(values, dtype=float)
    if matrix.ndim != 2:
        raise ValueError(f"{name}: ожидается двумерная матрица признаков")
    return matrix


def _as_float_vector(values, name):
    vector = np.asarray(values, dtype=float)
    if vector.ndim == 2 and vector.shape[1] == 1:
        vector = vector[:, 0]
    if vector.ndim != 1:
        raise ValueError(f"{name}: ожидается одномерный вектор")
    return vector


def _validate_training_setup(features, target, test_features, rate, epochs):
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("Обучающая выборка не должна быть пустой")
    if features.shape[0] != target.shape[0]:
        raise ValueError("Число строк признаков не совпадает с числом целей")
    if test_features.shape[1] != features.shape[1]:
        raise ValueError("Число признаков в test не совпадает с train")
    if not (np.isfinite(features).all() and np.isfinite(target).all()
            and np.isfinite(test_features).all()):
        raise ValueError("Данные должны содержать только конечные числа")
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError("learning_rate должен быть конечным положительным числом")
    if isinstance(epochs, bool) or not isinstance(epochs, (int, np.integer)) or epochs < 1:
        raise ValueError("epochs должен быть натуральным числом")


def _unpack(data):
    features = _as_float_matrix(data.train_features, "train_features")
    test_features = _as_float_matrix(data.test_features, "test_features")
    target = _as_float_vector(data.train_target, "train_target")
    _validate_training_setup(features, target, test_features, data.learning_rate, data.epochs)
    return features, target, test_features


# ---------- численное ядро ----------

def _stable_sigmoid(logits):
    """Сигмоида без переполнения: для z>=0 считает 1/(1+e^{-z}), иначе e^{z}/(1+e^{z})."""
    exp_neg = np.exp(-np.abs(logits))
    return np.where(logits >= 0, 1.0 / (1.0 + exp_neg), exp_neg / (1.0 + exp_neg))


def _run_gradient_descent(features, target, test_features, rate, epochs, grad_fn, loss_fn):
    """Полный пакетный градиентный спуск с нулевой инициализацией.

    На каждом шаге: один градиент по всему train, обновление параметров,
    затем вычисление функции потерь уже после обновления (history[0] --
    потеря после первого шага, длина history равна epochs).
    """
    weights = np.zeros(features.shape[1])
    bias = 0.0
    history = []
    for _ in range(int(epochs)):
        grad_w, grad_b = grad_fn(features, target, weights, bias)
        weights = weights - rate * grad_w
        bias = bias - rate * grad_b
        current_loss = float(loss_fn(features, target, weights, bias))
        if not np.isfinite(current_loss):
            raise ValueError("Оптимизация разошлась: масштабируйте признаки или уменьшите learning_rate")
        history.append(current_loss)
    return weights, float(bias), history


# ---------- модель 1: линейная регрессия (MSE) ----------

def _linear_residuals(features, target, weights, bias):
    return features @ weights + bias - target


def _linear_grad(features, target, weights, bias):
    residuals = _linear_residuals(features, target, weights, bias)
    grad_w = (2.0 / residuals.size) * (features.T @ residuals)
    grad_b = 2.0 * float(residuals.mean())
    return grad_w, grad_b


def _linear_loss(features, target, weights, bias):
    return float(np.mean(np.square(_linear_residuals(features, target, weights, bias))))


def train_linear_regression(data: RegressionInput) -> RegressionResult:
    """Собственная линейная регрессия: MSE-потеря, полный пакетный градиентный спуск.

    Возвращает веса, смещение, историю train-MSE после каждой эпохи и прогнозы для test.
    """
    features, target, test_features = _unpack(data)
    weights, bias, history = _run_gradient_descent(
        features, target, test_features, data.learning_rate, data.epochs,
        _linear_grad, _linear_loss,
    )
    predictions = test_features @ weights + bias
    return RegressionResult(weights=weights, bias=bias, loss_history=history, predictions=predictions)


# ---------- модель 2: бинарная логистическая регрессия (BCE) ----------

def _binary_loss(features, target, weights, bias):
    """Бинарная кросс-энтропия через поляризованную запись: BCE = mean(log(1+e^{-m})), m=(2y-1)*z."""
    margins = (2.0 * target - 1.0) * (features @ weights + bias)
    return float(np.mean(np.logaddexp(0.0, -margins)))


def _logistic_grad(features, target, weights, bias):
    residuals = _stable_sigmoid(features @ weights + bias) - target
    grad_w = (features.T @ residuals) / residuals.size
    grad_b = float(residuals.mean())
    return grad_w, grad_b


def train_logistic_classifier(data: ClassificationInput) -> ClassificationResult:
    """Собственный бинарный классификатор: линейный logit, BCE-потеря, градиентный спуск.

    Возвращает параметры, историю train-BCE, вероятности класса 1 для test
    и бинарные метки по порогу 0.5.
    """
    features, target, test_features = _unpack(data)
    if not np.isin(target, (0.0, 1.0)).all():
        raise ValueError("Метки классов должны быть 0 или 1")
    weights, bias, history = _run_gradient_descent(
        features, target, test_features, data.learning_rate, data.epochs,
        _logistic_grad, _binary_loss,
    )
    probabilities = _stable_sigmoid(test_features @ weights + bias)
    predictions = (probabilities >= 0.5).astype(int)
    return ClassificationResult(
        weights=weights, bias=bias, loss_history=history,
        probabilities=probabilities, predictions=predictions,
    )


# ---------- метрики и готовые baseline-модели ----------

def classification_metrics(target, predictions, probabilities) -> ClassificationMetrics:
    """ROC-AUC по вероятностям; Accuracy/Precision/Recall/F1 по бинарным меткам (позитив = 1)."""
    from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                                 recall_score, roc_auc_score)

    target = _as_float_vector(target, "target")
    if set(np.unique(target).tolist()) != {0.0, 1.0}:
        raise ValueError("ROC-AUC требует наличия обоих классов (0 и 1) в test_target")
    return ClassificationMetrics(
        roc_auc=float(roc_auc_score(target, probabilities)),
        accuracy=float(accuracy_score(target, predictions)),
        precision=float(precision_score(target, predictions, zero_division=0)),
        recall=float(recall_score(target, predictions, zero_division=0)),
        f1=float(f1_score(target, predictions, zero_division=0)),
    )


def baseline_models(train_size):
    """Готовые модели для сравнения. Одинаковые train/test для всех участников сравнения."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    return {
        # Логистическая регрессия sklearn: оптимизатор и L2-регуляризация по умолчанию.
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
        # Ограничение глубины 6: защита от вырождения дерева в запоминание train.
        "decision_tree": DecisionTreeClassifier(max_depth=6, random_state=42),
        # k=5; если train короче, k урезается до размера выборки.
        "knn": KNeighborsClassifier(n_neighbors=min(5, train_size)),
    }


def compare_classical_models(data: ClassificationInput) -> BaselineComparisonResult:
    """Обучает готовые LogisticRegression, DecisionTree и KNN на переданном train
    и считает метрики на переданном test.

    Результаты этих трёх моделей вместе с собственной (own_logistic) попадают
    в experiment_results.json по схеме:
    {"linear_regression": {"test_mse": число},
     "classification": {"own_logistic": {...}, "logistic_regression": {...},
                        "decision_tree": {...}, "knn": {...}}}.
    """
    features, target, test_features = _unpack(data)
    if set(np.unique(target).tolist()) != {0.0, 1.0}:
        raise ValueError("Для baseline-обучения нужны оба класса в train_target")
    metrics = {}
    for name, model in baseline_models(len(target)).items():
        model.fit(features, target)
        positive_column = int(np.flatnonzero(model.classes_ == 1)[0])
        probabilities = model.predict_proba(test_features)[:, positive_column]
        metrics[name] = classification_metrics(data.test_target, model.predict(test_features), probabilities)
    return BaselineComparisonResult(**metrics)
