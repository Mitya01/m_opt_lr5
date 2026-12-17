"""DE/rand/1/bin, многозапусковый Нелдер–Мид и последовательный гибрид."""
from operator import index

import numpy as np


def _reflect(x):
    """Зеркально вернуть координаты в единичный квадрат."""
    return 1.0 - np.abs(np.remainder(x, 2.0) - 1.0)


class _Run:
    """Общий счётчик. Все алгоритмы работают в нормированных координатах."""
    def __init__(self, f, bounds, budget):
        box = np.asarray(bounds, dtype=float)
        if box.shape != (2, 2) or not np.isfinite(box).all() or np.any(box[:, 0] >= box[:, 1]):
            raise ValueError("bounds must contain two finite increasing intervals")
        self.lower = box[:, 0]
        self.width = box[:, 1] - self.lower
        self.f = f
        self.budget = budget
        self.history = []
        self.x = None
        self.best = np.inf
        self.switches = []
        self.snapshots = []

    @property
    def nfe(self):
        return len(self.history)

    def evaluate(self, u):
        if self.nfe >= self.budget:
            raise RuntimeError("evaluation budget exhausted")
        x = self.lower + self.width * u
        value = float(self.f(x))
        if not np.isfinite(value):
            raise ValueError("objective must return a finite real number")
        if value < self.best:
            self.x, self.best = x.copy(), value
        self.history.append(self.best)
        return value

    def snapshot(self, method, points):
        self.snapshots.append(dict(nfe=self.nfe, method=method,
                                   points=self.lower + self.width * np.asarray(points),
                                   best_x=self.x.copy(), best_f=self.best))

    def result(self):
        return dict(x=self.x, f=self.best, nfe=self.nfe, history=np.array(self.history),
                    switches=self.switches, snapshots=self.snapshots)


def _de(run, rng, limit, pop, weight, crossover):
    size = min(limit, pop)
    points = rng.random((size, 2))
    values = np.array([run.evaluate(p) for p in points])
    run.snapshot("DE", points)
    next_mark = max(size + 1, limit // 2)
    while run.nfe < limit:
        # Все доноры берутся из предыдущего поколения.
        old = points.copy()
        count = min(size, limit - run.nfe)
        for i in range(count):
            donors = rng.choice(size - 1, size=3, replace=False)
            a, b, c = donors + (donors >= i)
            mutant = old[a] + weight * (old[b] - old[c])
            mask = rng.random(2) < crossover
            mask[rng.integers(2)] = True
            trial = _reflect(np.where(mask, mutant, old[i]))
            score = run.evaluate(trial)
            if score <= values[i]:
                points[i], values[i] = trial, score
        if run.nfe >= next_mark or run.nfe == limit:
            run.snapshot("DE", points)
            next_mark = limit
    return points, values


def _simplex_search(run, center, steps, tol):
    # Центр оценивается и учитывается даже при повторном использовании точки DE.
    vertices = [center]
    vertices.extend(_reflect(center + step) for step in steps)
    simplex = np.asarray(vertices[:run.budget - run.nfe])
    values = np.array([run.evaluate(p) for p in simplex])
    run.snapshot("NM", simplex)
    if len(simplex) < 3:
        return
    while run.nfe < run.budget:
        order = np.argsort(values, kind="stable")
        simplex, values = simplex[order], values[order]
        if np.max(np.ptp(simplex, axis=0)) <= tol:
            break
        mid = (simplex[0] + simplex[1]) / 2
        reflected = _reflect(2 * mid - simplex[2])
        fr = run.evaluate(reflected)
        if fr < values[0]:
            chosen, score = reflected, fr
            if run.nfe < run.budget:
                expanded = _reflect(mid + 2 * (reflected - mid))
                fe = run.evaluate(expanded)
                if fe < fr:
                    chosen, score = expanded, fe
            simplex[2], values[2] = chosen, score
        elif fr < values[1]:
            simplex[2], values[2] = reflected, fr
        else:
            if run.nfe == run.budget:
                break
            outside = fr < values[2]
            target = reflected if outside else simplex[2]
            contracted = _reflect(mid + 0.5 * (target - mid))
            fc = run.evaluate(contracted)
            if (outside and fc <= fr) or (not outside and fc < values[2]):
                simplex[2], values[2] = contracted, fc
            else:
                for i in (1, 2):
                    if run.nfe == run.budget:
                        break
                    simplex[i] = (simplex[0] + simplex[i]) / 2
                    values[i] = run.evaluate(simplex[i])
    run.snapshot("NM", simplex)


def _nm(run, rng, elite, step, tol):
    if elite is None:
        axes = np.eye(2) * step
    else:
        # Главные направления облака лучших особей в единичном квадрате.
        _, singular, vectors = np.linalg.svd(elite - elite.mean(axis=0), full_matrices=True)
        scales = np.zeros(2)
        scales[:len(singular)] = singular / np.sqrt(max(1, len(elite) - 1))
        axes = vectors * np.clip(scales, 1e-5, step)[:, None]
        lower, upper = elite.min(axis=0), elite.max(axis=0)
    restart = 0
    while run.nfe < run.budget:
        if elite is None:
            center = rng.random(2)
        elif restart < len(elite):
            center = elite[restart]
        else:
            center = rng.uniform(lower, upper)
        steps = axes * rng.choice([-1, 1], size=(2, 1))
        _simplex_search(run, center, steps, tol)
        restart += 1


def _solve(method, f, bounds, max_nfe, seed, constraints, pop=40, weight=0.7,
           crossover=0.9, de_share=0.60, elite_size=10, step=0.08, tol=1e-10):
    budget = index(max_nfe)
    pop, elite_size = index(pop), index(elite_size)
    if constraints is not None and len(constraints):
        raise ValueError("variant 17 supports box bounds only")
    if budget < 1 or pop < 4 or not 1 <= elite_size <= pop:
        raise ValueError("invalid budget, population or elite size")
    if not (0 < weight <= 2 and 0 <= crossover <= 1 and 0 < de_share < 1
            and 1e-5 <= step <= 1 and 0 < tol < 1):
        raise ValueError("invalid search parameters")
    rng = np.random.default_rng(seed)
    run = _Run(f, bounds, budget)
    if method == "nm":
        _nm(run, rng, None, step, tol)
    else:
        limit = budget if method == "de" else max(1, int(budget * de_share))
        points, values = _de(run, rng, limit, pop, weight, crossover)
        if limit < budget:
            elite = points[np.argsort(values, kind="stable")[:elite_size]]
            run.switches.append(run.nfe)
            _nm(run, rng, elite, step, tol)
    return run.result()


def optimize(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Гибрид. switches содержит число вызовов f перед передачей управления NM."""
    return _solve("hybrid", f, bounds, max_nfe, seed, constraints, **params)


def optimize_de(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Самостоятельная дифференциальная эволюция."""
    return _solve("de", f, bounds, max_nfe, seed, constraints, **params)


def optimize_nm(f, bounds, max_nfe=10000, seed=None, constraints=None, **params):
    """Самостоятельный Нелдер–Мид со случайными перезапусками."""
    return _solve("nm", f, bounds, max_nfe, seed, constraints, **params)
