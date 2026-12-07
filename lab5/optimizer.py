import numpy as np

from components import _prepare, archive_weights


# ----- параметры гибрида (вариант 9) -----

DEFAULTS = {
    "archive_size": 30,
    "ants_per_iter": 10,
    "q": 0.1,
    "xi": 0.85,
    "temperature_scale": 0.1,
    "temperature_ratio": 1e-8,
    "kernel_floor": 0.85,
}


# ----- учет вычислений и истории -----

class Budget:
    """ хранит бюджет, лучший результат и данные для рисунков """

    def __init__(self, f, bounds, max_nfe):
        """ проверяет исходные данные и создает счетчик """

        self.lower, self.upper = _prepare(bounds, max_nfe)
        self.f = f
        self.max_nfe = max_nfe
        self.nfe = 0
        self.best_x = None
        self.best_f = np.inf
        self.history = []
        self.trajectory = []
        self.switches = []
        self.snapshots = []

    @property
    def left(self):
        """ возвращает оставшееся число вычислений """

        return self.max_nfe - self.nfe

    def eval(self, point):
        """ вычисляет f в допустимой точке и обновляет общий рекорд """

        if self.left <= 0:
            raise RuntimeError("Бюджет вычислений исчерпан")
        point = np.clip(np.asarray(point, dtype=float), self.lower, self.upper)
        self.nfe += 1
        value = float(self.f(point.copy()))
        if not np.isfinite(value):
            raise ValueError("Целевая функция должна возвращать конечное число")
        if value < self.best_f:
            self.best_x = point.copy()
            self.best_f = value
            self.trajectory.append((self.nfe, point.copy()))
        self.history.append(self.best_f)
        return value

    def snap(self, name, points):
        """ сохраняет положения точек независимо от дальнейшего движения """

        self.snapshots.append((self.nfe, name, np.array(points, dtype=float).copy()))

    def result(self):
        """ возвращает результат в формате задания преподавателя """

        return {
            "x": self.best_x.copy(),
            "f": self.best_f,
            "nfe": self.nfe,
            "history": self.history,
            "trajectory": self.trajectory,
            "switches": self.switches,
            "snapshots": self.snapshots,
        }


# ----- точка входа для запуска и битвы -----

def optimize(f, bounds, max_nfe=10_000, seed=None, constraints=None, **params):
    """
    ищет минимум операторным гибридом ACO_R и SA для варианта 9

    f - функция двух переменных, доступная только через вычисление значения
    bounds - две пары нижних и верхних границ
    max_nfe - бюджет, включая создание архива и кандидатов муравьев
    seed - зерно генератора случайных чисел
    constraints - для этого варианта допускается None или пустой список
    params - параметры из DEFAULTS, обычно используются значения по умолчанию

    каждый муравей выбирает решение-ядро из архива и строит соседнего кандидата;
    кандидат принимается в архив по критерию Метрополиса: улучшение относительно
    замещаемого худшего решения принимается всегда, ухудшение - с вероятностью
    exp(-delta / T). ширина гауссовых ядер, играющая роль испарения феромона,
    привязана к температуре и убывает вместе с ней по мере расходования бюджета
    """

    if constraints:
        raise ValueError("Вариант 9 поддерживает только прямоугольные границы")
    unknown = set(params) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Неизвестные параметры: {sorted(unknown)}")
    settings = {**DEFAULTS, **params}
    k = settings["archive_size"]
    m = settings["ants_per_iter"]
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("Размер архива должен быть положительным целым числом")
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("Число муравьев должно быть положительным целым числом")
    numbers = np.array([settings["q"], settings["xi"], settings["temperature_scale"]])
    if not np.all(np.isfinite(numbers)) or np.any(numbers <= 0):
        raise ValueError("Параметры q, xi и масштаб температуры должны быть положительными")
    if not 0 < settings["temperature_ratio"] <= 1:
        raise ValueError("Отношение температур должно находиться в (0, 1]")
    if not 0 < settings["kernel_floor"] <= 1:
        raise ValueError("Поле ширины ядер должно находиться в (0, 1]")

    budget = Budget(f, bounds, max_nfe)
    rng = np.random.default_rng(seed)
    width = budget.upper - budget.lower
    # если бюджет меньше архива, оцениваем только допустимое число точек
    count = min(k, max_nfe)
    archive = rng.uniform(budget.lower, budget.upper, size=(count, 2))
    values = np.array([budget.eval(point) for point in archive])
    # архив хранится отсортированным по значению, вес решения задается рангом
    order = np.argsort(values, kind="stable")
    archive, values = archive[order], values[order]
    budget.snap("Начальный архив", archive)
    cumulative = np.cumsum(archive_weights(count, settings["q"]))
    # база температуры - текущий разброс значений архива, а не известный минимум
    value_floor = np.finfo(float).eps * max(1.0, float(np.max(np.abs(values))))
    remaining_at_start = budget.left
    base_nfe = budget.nfe
    snapshots_at = [base_nfe + remaining_at_start / 3, base_nfe + 2 * remaining_at_start / 3]
    level = 0
    accepted_improve = 0
    accepted_uphill = 0
    rejected = 0
    attempts = 0
    temperature_start = settings["temperature_scale"] * max(float(np.ptp(values)), value_floor)
    kernel_scale = settings["xi"]
    budget.switches.append((budget.nfe, "Начало операторного ACO_R + SA"))

    while budget.left:
        progress = (budget.nfe - base_nfe) / max(1, remaining_at_start)
        # относительное охлаждение: 1 в начале, temperature_ratio в конце
        decay = settings["temperature_ratio"] ** progress
        # температура пропорциональна текущему разбросу значений архива,
        # поэтому масштаб принятия не зависит от масштаба функции
        temperature = settings["temperature_scale"] * max(float(np.ptp(values)),
                                                         value_floor) * decay
        # испарение феромона: ширина ядер убывает вместе с температурой,
        # пол kernel_floor не дает ядрам сжаться в точку до конца поиска
        kernel_scale = settings["xi"] * max(settings["kernel_floor"], decay)
        batch = min(m, budget.left)
        for _ in range(batch):
            r = rng.random()
            index = min(int(np.searchsorted(cumulative, r, side="right")), count - 1)
            if count > 1:
                # разброс ядра - среднее расстояние до остальных решений архива
                sigma = kernel_scale * np.sum(np.abs(archive - archive[index]),
                                              axis=0) / (count - 1)
            else:
                sigma = 0.1 * width
            candidate = np.clip(archive[index] + rng.normal(size=2) * sigma,
                                budget.lower, budget.upper)
            value = budget.eval(candidate)
            attempts += 1
            # кандидат сравнивается с замещаемым (худшим) решением архива
            difference = value - values[count - 1]
            if difference <= 0 or rng.random() < np.exp(-difference / temperature):
                # принятый кандидат замещает худшее решение архива
                archive[count - 1] = candidate
                values[count - 1] = value
                order = np.argsort(values, kind="stable")
                archive, values = archive[order], values[order]
                if difference <= 0:
                    accepted_improve += 1
                else:
                    accepted_uphill += 1
                    budget.switches.append((budget.nfe, "SA принял ухудшение в архив"))
            else:
                rejected += 1
        if level == 0 and budget.nfe >= snapshots_at[0]:
            budget.snap("Архив, 1/3 бюджета", archive)
            level = 1
        elif level == 1 and budget.nfe >= snapshots_at[1]:
            budget.snap("Архив, 2/3 бюджета", archive)
            level = 2

    budget.snap("Конечный архив", archive)
    result = budget.result()
    result["diagnostics"] = {
        "sa_attempts": attempts,
        "sa_improved": accepted_improve,
        "sa_uphill": accepted_uphill,
        "sa_rejected": rejected,
        "temperature_start": temperature_start,
        "kernel_scale_end": kernel_scale,
    }
    return result
