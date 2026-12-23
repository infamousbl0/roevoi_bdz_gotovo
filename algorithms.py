import numpy as np


METHODS = ("PSO", "PSO+", "GA", "GA+")


def decode(keys):
    return np.argsort(-keys, axis=1, kind="stable")


def swaps(rows, rng):
    count, n = rows.shape
    i = rng.integers(n, size=count)
    j = (i + rng.integers(1, n, size=count)) % n
    k = np.arange(count)
    rows[k, i], rows[k, j] = rows[k, j], rows[k, i]


def offspring(population, costs, rng, modified, mutation, crossover):
    size, n = population.shape
    contests = rng.integers(size, size=(2, size, 3))
    winners = np.take_along_axis(contests, costs[contests].argmin(2)[..., None], 2)
    first, second = population[winners[..., 0]]
    if modified:
        mask = rng.random(first.shape) < 0.5
        occupied = np.zeros_like(mask)
        np.put_along_axis(occupied, first, mask, axis=1)
        available = ~np.take_along_axis(occupied, second, axis=1)
        children = first.copy()
        children[~mask] = second[available]
    else:
        children = first.copy()
        for child, donor in zip(children, second):
            left, right = sorted(rng.choice(n + 1, 2, replace=False))
            used = np.zeros(n, dtype=bool)
            used[child[left:right]] = True
            circular = np.concatenate((donor[right:], donor[:right]))
            free = circular[~used[circular]]
            child[right:] = free[:n - right]
            child[:left] = free[n - right:]
    skip = rng.random(size) >= crossover
    children[skip] = first[skip]
    selected = rng.random(size) < mutation
    part = children[selected]
    swaps(part, rng)
    children[selected] = part
    return children


def solve(problem, method, seed, size=32, budget=6400, social=1.5,
          inertia=0.73, mutation=0.25, crossover=0.9):
    if method not in METHODS or size < 4 or budget < size or budget % size:
        raise ValueError("Проверьте метод, размер и кратность бюджета")
    if not (0 <= mutation <= 1 and 0 <= crossover <= 1 and 0 <= inertia <= 1 and social >= 0):
        raise ValueError("Некорректный коэффициент")
    rng = np.random.default_rng(seed)
    start = problem.calls
    keys = rng.random((size, problem.n))
    velocity = np.zeros_like(keys)
    population = decode(keys)
    costs = problem.evaluate(population)
    memory, records = keys.copy(), costs.copy()
    best = costs.min()
    leader = population[costs.argmin()].copy()
    history = []
    for step in range(budget // size):
        if step and method.startswith("PSO"):
            guide = memory[records.argmin()]
            velocity = (inertia * velocity + 1.5 * rng.random(keys.shape) * (memory - keys)
                        + social * rng.random(keys.shape) * (guide - keys))
            keys = np.clip(keys + velocity, 0, 1)
            if method == "PSO+":
                local = records.argsort(kind="stable")[-(size // 4):]
                trials = np.tile(guide, (len(local), 1))
                swaps(trials, rng)
                keys[local] = trials
                velocity[local] = 0
            population = decode(keys)
            costs = problem.evaluate(population)
            better = costs < records
            records[better], memory[better] = costs[better], keys[better]
        elif step:
            children = offspring(population, costs, rng, method == "GA+", mutation, crossover)
            values = problem.evaluate(children)
            if method == "GA+":
                combined = np.concatenate((costs, values))
                keep = combined.argsort(kind="stable")[:size]
                population = np.vstack((population, children))[keep]
                costs = combined[keep]
            else:
                population, costs = children, values
        index = costs.argmin()
        if costs[index] < best:
            best, leader = costs[index], population[index].copy()
        diversity = np.mean(population != leader)
        history.append((step, problem.calls - start, int(best), float(costs.mean()), float(diversity)))
    return int(best), leader, history
