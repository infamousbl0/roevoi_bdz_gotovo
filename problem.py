from pathlib import Path

import numpy as np


DATA = Path(__file__).parent / "data"


class QAP:
    def __init__(self, path=DATA / "lipa70a.dat"):
        numbers = list(map(int, Path(path).read_text(encoding="ascii").split()))
        if not numbers or numbers[0] < 2 or len(numbers) != 1 + 2 * numbers[0] ** 2:
            raise ValueError("Ожидаются размер и две квадратные матрицы")
        self.n = numbers[0]
        self.a, self.b = np.array(numbers[1:], dtype=np.int64).reshape(2, self.n, self.n)
        self.i, self.j = np.nonzero(self.a != 1)
        self.weights = self.a[self.i, self.j] - 1
        self.total = self.b.sum()
        self.calls = 0

    def validate(self, batch):
        if batch.ndim != 2 or batch.shape[1] != self.n or batch.dtype.kind not in "iu":
            raise ValueError("Нужны целочисленные перестановки длины n")
        if not np.all(np.sort(batch, axis=1) == np.arange(self.n)):
            raise ValueError("Повтор или пропуск индекса")

    def evaluate(self, batch):
        self.validate(batch)
        values = self.b[batch[:, self.i], batch[:, self.j]]
        self.calls += len(batch)
        return self.total + values @ self.weights

    def direct(self, permutation):
        p = np.asarray(permutation)
        self.validate(p[None, :])
        return sum(int(self.a[i, j]) * int(self.b[p[i], p[j]])
                   for i in range(self.n) for j in range(self.n))


def reference(problem):
    n, cost, *order = map(int, (DATA / "lipa70a.sln").read_text().split())
    if n != problem.n or problem.direct(np.array(order) - 1) != cost:
        raise ValueError("Несовпадение с эталоном QAPLIB")
    return cost
