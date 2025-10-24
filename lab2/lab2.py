import os
import time
import heapq
import random
import statistics
from dataclasses import dataclass
from typing import List, Iterator, Optional
import pandas as pd


@dataclass(frozen=True)
class ComplexNumber:
    re: float
    im: float

    def __add__(self, other: "ComplexNumber"):
        return ComplexNumber(self.re + other.re, self.im + other.im)

    def __sub__(self, other: "ComplexNumber"):
        return ComplexNumber(self.re - other.re, self.im - other.im)

    def __repr__(self) -> str:
        sign = "+" if self.im >= 0 else "-"
        return f"{self.re} {sign} {abs(self.im)}i"


def _chunkify(seq: List[int], n_chunks: int) -> List[List[int]]:
    n = len(seq)
    if n_chunks <= 0:
        n_chunks = 1
    size = max(1, (n + n_chunks - 1) // n_chunks)
    return [seq[i : i + size] for i in range(0, n, size)]


def _sort_chunk(chunk: List[int]) -> List[int]:
    return sorted(chunk)


def parallel_sort(data: List[int], processes: Optional[int] = None) -> List[int]:
    """
    Dzieli wejście na kawałki, sortuje każdy w oddzielnym procesie,
    a następnie scala posortowane listy przez heapq.merge.
    """
    if processes is None or processes <= 0:
        processes = os.cpu_count() or 1
    processes = max(1, min(processes, os.cpu_count() or 1))
    chunks = _chunkify(data, processes)

    if processes == 1 or len(chunks) == 1:
        return sorted(data)

    import multiprocessing as mp
    with mp.Pool(processes=processes) as pool:
        sorted_chunks = pool.map(_sort_chunk, chunks)

    return list(heapq.merge(*sorted_chunks))


class fibonacci:
    def __init__(self, steps: int):
        if steps < 0:
            raise ValueError("steps musi być nieujemne")
        self.steps = steps
        self._count = 0
        self._a, self._b = 0, 1  # F0=0, F1=1

    def __iter__(self) -> Iterator[int]:
        return self

    def __next__(self) -> int:
        if self._count >= self.steps:
            raise StopIteration
        val = self._a
        self._a, self._b = self._b, self._a + self._b
        self._count += 1
        return val
    

def benchmark_parallel_sort(
    sizes: list[int],
    process_counts: list[int],
    trials: int = 3,
    seed: int = 1234,
):


    rng = random.Random(seed)
    results = []
    max_procs = os.cpu_count() or 1
    process_counts = [max(1, min(p, max_procs)) for p in process_counts]
    process_counts = sorted(set(process_counts))

    for n in sizes:
        base = [rng.randrange(0, 10_000_000) for _ in range(n)]
        golden = sorted(base)
        for p in process_counts:
            times = []
            for _ in range(trials):
                t0 = time.perf_counter()
                out = parallel_sort(list(base), processes=p)
                t1 = time.perf_counter()
                assert out == golden, "Sortowanie zwróciło błędny wynik!"
                times.append(t1 - t0)
            results.append(
                {
                    "size": n,
                    "processes": p,
                    "trials": trials,
                    "time_mean_s": statistics.fmean(times),
                    "time_median_s": statistics.median(times),
                    "time_min_s": min(times),
                    "time_max_s": max(times),
                }
            )
    return pd.DataFrame(results).sort_values(["size", "processes"]).reset_index(drop=True)


if __name__ == "__main__":
    # Szybkie testy jednostkowe
    a = ComplexNumber(2, 3)
    b = ComplexNumber(-1, 5)
    assert (a + b) == ComplexNumber(1, 8)
    assert (a - b) == ComplexNumber(3, -2)
    assert list(fibonacci(7)) == [0, 1, 1, 2, 3, 5, 8]

    # Parametry benchmarku (dostosuj według potrzeb)
    sizes = [10_000, 50_000, 100_000]
    cpu = os.cpu_count() or 1
    process_counts = [p for p in [1, 2, 4, 8] if p <= cpu]

    df = benchmark_parallel_sort(sizes, process_counts, trials=3, seed=2025)
    print(df)

    # Wykres
    import matplotlib.pyplot as plt
    for n in sorted(df["size"].unique()):
        sub = df[df["size"] == n]
        plt.plot(sub["processes"], sub["time_mean_s"], marker="o", label=f"N={n}")
    plt.xlabel("Liczba procesów")
    plt.ylabel("Średni czas [s]")
    plt.title("Sortowanie równoległe: czas vs liczba procesów")
    plt.legend(title="Rozmiar danych")
    plt.grid(True)
    plt.tight_layout()
    plt.show()