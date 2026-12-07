import numpy as np


# ----- проверка исходных данных -----

def _prepare(bounds, max_nfe):
    """ проверяет область поиска и бюджет вычислений """

    bounds = np.asarray(bounds, dtype=float)
    if bounds.shape != (2, 2) or not np.all(np.isfinite(bounds)):
        raise ValueError("Границы должны быть конечным массивом размера (2, 2)")
    if np.any(bounds[:, 0] >= bounds[:, 1]):
        raise ValueError("Нижняя граница должна быть меньше верхней")
    if not isinstance(max_nfe, (int, np.integer)) or max_nfe < 1:
        raise ValueError("Бюджет должен быть положительным целым числом")
    return bounds[:, 0], bounds[:, 1]


# ----- вероятности выбора решения из архива -----

def archive_weights(k, q):
    """ возвращает нормированные гауссовы веса рангов архива ACO_R """

    ranks = np.arange(1, k + 1)
    weights = np.exp(-((ranks - 1) ** 2) / (2 * (q * k) ** 2))
    return weights / weights.sum()


# ----- муравьиный алгоритм ACO_R -----

def aco_r(f, bounds, max_nfe=10_000, seed=None, *,
          archive_size=30, ants_per_iter=10, q=0.1, xi=0.85):
    """
    ищет минимум функции f муравьиным алгоритмом ACO_R

    bounds - границы двух координат
    max_nfe - максимальное число вычислений f, включая начальный архив
    seed - зерно генератора для воспроизводимости
    archive_size - размер архива лучших решений
    ants_per_iter - число новых решений муравьев за итерацию
    q - острота весов: малое q смещает выбор к лучшим решениям архива
    xi - ширина гауссовых ядер относительно среднего разброса архива

    возвращает словарь с лучшей точкой x, значением f и числом вычислений nfe
    """

    lower, upper = _prepare(bounds, max_nfe)
    if not isinstance(archive_size, (int, np.integer)) or archive_size < 1:
        raise ValueError("Размер архива должен быть положительным целым числом")
    if not isinstance(ants_per_iter, (int, np.integer)) or ants_per_iter < 1:
        raise ValueError("Число муравьев должно быть положительным целым числом")
    parameters = np.array([q, xi])
    if not np.all(np.isfinite(parameters)) or np.any(parameters <= 0):
        raise ValueError("Параметры q и xi должны быть положительными числами")
    rng = np.random.default_rng(seed)
    # если бюджет меньше архива, оцениваем только допустимое число точек
    k = min(archive_size, max_nfe)
    archive = rng.uniform(lower, upper, size=(k, 2))
    values = np.array([float(f(point.copy())) for point in archive])
    probs = archive_weights(k, q)
    cumulative = np.cumsum(probs)
    nfe = k

    while nfe < max_nfe:
        # каждый муравей выбирает решение архива и предлагает соседнюю точку
        for _ in range(min(ants_per_iter, max_nfe - nfe)):
            index = min(int(np.searchsorted(cumulative, rng.random(), side="right")), k - 1)
            if k > 1:
                # разброс ядер задается средним расстоянием до остальных решений
                sigma = xi * np.sum(np.abs(archive - archive[index]), axis=0) / (k - 1)
            else:
                sigma = 0.1 * (upper - lower)
            candidate = np.clip(archive[index] + rng.normal(size=2) * sigma, lower, upper)
            value = float(f(candidate.copy()))
            nfe += 1
            # новое решение всегда попадает в архив, худшие решения удаляются
            order = np.argsort(np.append(values, value), kind="stable")[:k]
            archive = np.vstack((archive, candidate))[order]
            values = np.append(values, value)[order]

    best = int(np.argmin(values))
    return {"x": archive[best].copy(), "f": float(values[best]), "nfe": nfe}


# ----- имитация отжига -----

def simulated_annealing(f, bounds, max_nfe=10_000, seed=None, *,
                        temperature_start=0.5, temperature_end=1e-6,
                        step_start=0.1, step_end=1e-5):
    """
    ищет минимум функции f имитацией отжига

    temperature_start, temperature_end - начальная и конечная температуры
    step_start, step_end - начальный и конечный шаги как доли ширины области
    температура и шаг геометрически уменьшаются по мере расходования бюджета

    возвращает лучшую посещенную точку, ее значение и число вычислений
    """

    lower, upper = _prepare(bounds, max_nfe)
    parameters = np.array([temperature_start, temperature_end, step_start, step_end])
    if not np.all(np.isfinite(parameters)) or np.any(parameters <= 0):
        raise ValueError("Температуры и относительные шаги должны быть положительными")
    rng = np.random.default_rng(seed)
    position = rng.uniform(lower, upper)
    value = float(f(position.copy()))
    best_position, best_value = position.copy(), value
    for nfe in range(1, max_nfe):
        # доля израсходованного бюджета задает температуру и масштаб шага
        progress = (nfe - 1) / max(1, max_nfe - 2)
        temperature = temperature_start * (temperature_end / temperature_start) ** progress
        step = step_start * (step_end / step_start) ** progress
        candidate = np.clip(position + rng.normal(size=2) * step * (upper - lower),
                            lower, upper)
        candidate_value = float(f(candidate.copy()))
        difference = candidate_value - value
        # улучшение принимаем всегда, ухудшение - по критерию Метрополиса
        if difference <= 0 or rng.random() < np.exp(-difference / temperature):
            position, value = candidate, candidate_value
        if candidate_value < best_value:
            # рекорд хранится отдельно от текущей точки, которая может ухудшаться
            best_position, best_value = candidate.copy(), candidate_value
    return {"x": best_position, "f": best_value, "nfe": max_nfe}
