#!/usr/bin/env python3
"""Permutation-based genetic algorithm for the N-Queens problem."""
from __future__ import annotations

import argparse
import logging
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LOGGER = logging.getLogger("nqueens")


class SelectionMethod(str, Enum):
    TOURNAMENT = "tournament"
    ROULETTE = "roulette"
    RANK = "rank"


class CrossoverMethod(str, Enum):
    SINGLE_POINT = "single_point"
    TWO_POINT = "two_point"
    UNIFORM = "uniform"
    PMX = "pmx"


@dataclass(frozen=True)
class GeneticAlgorithmConfig:
    population_size: int = 80
    board_size: int = 8
    mutation_rate: float = 0.20
    crossover_rate: float = 0.90
    max_generations: int = 2000
    elitism_count: int = 2
    tournament_size: int = 3
    selection_method: SelectionMethod = SelectionMethod.TOURNAMENT
    crossover_method: CrossoverMethod = CrossoverMethod.PMX
    early_stopping_patience: int = 150
    parallel_evaluation: bool = False
    max_workers: int = 4
    seed: int = 42

    def validate(self) -> None:
        if self.board_size < 1:
            raise ValueError("board_size must be >= 1.")
        if self.population_size < 2:
            raise ValueError("population_size must be >= 2.")
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be in [0, 1].")
        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate must be in [0, 1].")
        if self.max_generations < 1 or self.early_stopping_patience < 1:
            raise ValueError("Generation limit and patience must be positive.")
        if not 0 <= self.elitism_count < self.population_size:
            raise ValueError("elitism_count must be in [0, population_size).")
        if not 1 <= self.tournament_size <= self.population_size:
            raise ValueError("tournament_size must be in [1, population_size].")
        if self.max_workers < 1:
            raise ValueError("max_workers must be >= 1.")


Individual = tuple[int, ...]
Evaluated = tuple[Individual, int]


def fitness_worker(individual: Individual) -> int:
    return AdvancedNQueensSolver.calculate_fitness(individual)


class AdvancedNQueensSolver:
    def __init__(self, config: GeneticAlgorithmConfig) -> None:
        config.validate()
        self.config = config
        self.rng = random.Random(config.seed)
        self.np_rng = np.random.default_rng(config.seed)
        self.population: list[Individual] = []
        self.best_fitness_history: list[int] = []
        self.average_fitness_history: list[float] = []
        self.best_solution: Individual | None = None
        self.best_fitness = float("inf")
        self.generation_count = 0
        self.stagnation_count = 0

    def initialize_population(self) -> list[Individual]:
        population = []
        for _ in range(self.config.population_size):
            individual = list(range(self.config.board_size))
            self.rng.shuffle(individual)
            population.append(tuple(individual))
        return population

    @staticmethod
    def calculate_fitness(individual: Sequence[int]) -> int:
        """Count attacking diagonal pairs; row/column conflicts are impossible."""
        n = len(individual)
        if n == 0 or sorted(individual) != list(range(n)):
            raise ValueError("An individual must be a non-empty permutation of range(n).")

        descending = [0] * (2 * n - 1)
        ascending = [0] * (2 * n - 1)
        for column, row in enumerate(individual):
            descending[row - column + n - 1] += 1
            ascending[row + column] += 1

        return sum(v * (v - 1) // 2 for v in descending + ascending)

    def evaluate_population(self, population: Sequence[Individual]) -> list[Evaluated]:
        if not population:
            raise ValueError("Population cannot be empty.")
        if self.config.parallel_evaluation and len(population) > 1:
            with ProcessPoolExecutor(max_workers=self.config.max_workers) as pool:
                scores = list(pool.map(fitness_worker, population))
        else:
            scores = [self.calculate_fitness(ind) for ind in population]
        return list(zip(population, scores))

    def select_parents(self, evaluated: Sequence[Evaluated]) -> list[Individual]:
        method = self.config.selection_method
        if method is SelectionMethod.TOURNAMENT:
            return self._tournament_selection(evaluated)
        if method is SelectionMethod.ROULETTE:
            return self._roulette_selection(evaluated)
        if method is SelectionMethod.RANK:
            return self._rank_selection(evaluated)
        raise ValueError(f"Unsupported selection method: {method}")

    def _tournament_selection(self, evaluated: Sequence[Evaluated]) -> list[Individual]:
        selected = []
        for _ in range(self.config.population_size):
            group = self.rng.sample(list(evaluated), self.config.tournament_size)
            selected.append(min(group, key=lambda item: item[1])[0])
        return selected

    def _roulette_selection(self, evaluated: Sequence[Evaluated]) -> list[Individual]:
        scores = np.asarray([score for _, score in evaluated], dtype=np.float64)
        weights = scores.max() - scores + 1.0
        probabilities = weights / weights.sum()
        chosen = self.np_rng.choice(
            len(evaluated), size=self.config.population_size, p=probabilities
        )
        return [evaluated[int(i)][0] for i in chosen]

    def _rank_selection(self, evaluated: Sequence[Evaluated]) -> list[Individual]:
        ranked = sorted(evaluated, key=lambda item: item[1])
        weights = np.arange(len(ranked), 0, -1, dtype=np.float64)
        chosen = self.np_rng.choice(
            len(ranked), size=self.config.population_size, p=weights / weights.sum()
        )
        return [ranked[int(i)][0] for i in chosen]

    def crossover(
        self, parent1: Individual, parent2: Individual
    ) -> tuple[Individual, Individual]:
        self._validate_parents(parent1, parent2)
        n = self.config.board_size
        if self.rng.random() >= self.config.crossover_rate or n < 2:
            return parent1, parent2

        method = self.config.crossover_method
        if method is CrossoverMethod.PMX:
            return self._pmx(parent1, parent2)
        if method is CrossoverMethod.SINGLE_POINT:
            point = self.rng.randint(1, n - 1)
            return (
                self._repair(parent1[:point] + parent2[point:]),
                self._repair(parent2[:point] + parent1[point:]),
            )
        if method is CrossoverMethod.TWO_POINT:
            if n == 2:
                left, right = 0, 1
            else:
                left, right = sorted(self.rng.sample(range(1, n), 2))
            return (
                self._repair(parent1[:left] + parent2[left:right] + parent1[right:]),
                self._repair(parent2[:left] + parent1[left:right] + parent2[right:]),
            )
        if method is CrossoverMethod.UNIFORM:
            raw1, raw2 = [], []
            for a, b in zip(parent1, parent2):
                if self.rng.random() < 0.5:
                    raw1.append(a)
                    raw2.append(b)
                else:
                    raw1.append(b)
                    raw2.append(a)
            return self._repair(raw1), self._repair(raw2)
        raise ValueError(f"Unsupported crossover method: {method}")

    def _validate_parents(self, *parents: Individual) -> None:
        expected = list(range(self.config.board_size))
        if any(len(p) != self.config.board_size or sorted(p) != expected for p in parents):
            raise ValueError("Crossover parents must be valid board-sized permutations.")

    @staticmethod
    def _repair(candidate: Sequence[int]) -> Individual:
        """Replace repeated genes with missing values, retaining gene order."""
        n = len(candidate)
        missing = iter(value for value in range(n) if value not in candidate)
        seen: set[int] = set()
        result = []
        for gene in candidate:
            if gene not in seen:
                result.append(gene)
                seen.add(gene)
            else:
                result.append(next(missing))
        return tuple(result)

    def _pmx(
        self, parent1: Individual, parent2: Individual
    ) -> tuple[Individual, Individual]:
        n = self.config.board_size
        left, right = sorted(self.rng.sample(range(n), 2))

        def make_child(first: Individual, second: Individual) -> Individual:
            child: list[int | None] = [None] * n
            child[left:right + 1] = first[left:right + 1]
            segment = set(first[left:right + 1])
            for index in range(left, right + 1):
                value = second[index]
                if value in segment:
                    continue
                position = index
                while left <= position <= right:
                    position = second.index(first[position])
                child[position] = value
            for index in range(n):
                if child[index] is None:
                    child[index] = second[index]
            result = tuple(int(value) for value in child)
            if sorted(result) != list(range(n)):
                raise RuntimeError("PMX generated an invalid permutation.")
            return result

        return make_child(parent1, parent2), make_child(parent2, parent1)

    def mutate(self, individual: Individual) -> Individual:
        if self.rng.random() >= self.config.mutation_rate or len(individual) < 2:
            return individual
        genes = list(individual)
        left, right = sorted(self.rng.sample(range(len(genes)), 2))
        operation = self.rng.choice(("swap", "scramble", "inversion"))
        if operation == "swap":
            genes[left], genes[right] = genes[right], genes[left]
        elif operation == "scramble":
            segment = genes[left:right + 1]
            self.rng.shuffle(segment)
            genes[left:right + 1] = segment
        else:
            genes[left:right + 1] = reversed(genes[left:right + 1])
        return tuple(genes)

    def create_new_generation(
        self, evaluated: Sequence[Evaluated], parents: Sequence[Individual]
    ) -> list[Individual]:
        ranked = sorted(evaluated, key=lambda item: item[1])
        next_population = [
            individual for individual, _ in ranked[:self.config.elitism_count]
        ]
        mating_pool = list(parents)
        self.rng.shuffle(mating_pool)
        while len(next_population) < self.config.population_size:
            if len(mating_pool) >= 2:
                p1, p2 = self.rng.sample(mating_pool, 2)
            else:
                p1 = p2 = mating_pool[0]
            c1, c2 = self.crossover(p1, p2)
            next_population.append(self.mutate(c1))
            if len(next_population) < self.config.population_size:
                next_population.append(self.mutate(c2))
        return next_population

    def solve(self) -> tuple[Individual | None, int, float]:
        if self.config.board_size in (2, 3):
            LOGGER.warning("%d-Queens has no solution.", self.config.board_size)
            return None, 0, 0.0

        started = time.perf_counter()
        self.population = self.initialize_population()
        self.best_fitness_history.clear()
        self.average_fitness_history.clear()
        self.best_solution = None
        self.best_fitness = float("inf")
        self.generation_count = 0
        self.stagnation_count = 0

        for generation in range(1, self.config.max_generations + 1):
            evaluated = self.evaluate_population(self.population)
            scores = [score for _, score in evaluated]
            current_best = min(scores)
            self.best_fitness_history.append(current_best)
            self.average_fitness_history.append(float(np.mean(scores)))
            self.generation_count = generation

            candidate = min(evaluated, key=lambda item: item[1])[0]
            if current_best < self.best_fitness:
                self.best_fitness = current_best
                self.best_solution = candidate
                self.stagnation_count = 0
                LOGGER.info(
                    "Generation %d: best=%d conflicts, mean=%.3f",
                    generation, current_best, np.mean(scores),
                )
            else:
                self.stagnation_count += 1

            if current_best == 0:
                LOGGER.info("Solution found at generation %d.", generation)
                break
            if self.stagnation_count >= self.config.early_stopping_patience:
                LOGGER.info("Early stopping: no improvement.")
                break

            parents = self.select_parents(evaluated)
            self.population = self.create_new_generation(evaluated, parents)

        return (
            self.best_solution,
            self.generation_count,
            time.perf_counter() - started,
        )

    def plot_solution(self, solution: Individual, output_path: Path) -> None:
        if self.calculate_fitness(solution) != 0:
            raise ValueError("Cannot visualize a chromosome with conflicts.")
        n = len(solution)
        fig, ax = plt.subplots(figsize=(max(5, n * 0.65), max(5, n * 0.65)))
        for row in range(n):
            for col in range(n):
                ax.add_patch(plt.Rectangle(
                    (col, row), 1, 1,
                    facecolor="#f4f4f4" if (row + col) % 2 == 0 else "#9e9e9e",
                    edgecolor="black", linewidth=0.6,
                ))
        for col, row in enumerate(solution):
            ax.text(col + 0.5, row + 0.5, "♛", ha="center", va="center",
                    fontsize=max(14, 220 // n), color="darkred")
        ax.set(xlim=(0, n), ylim=(0, n), aspect="equal", title=f"{n}-Queens solution")
        ax.set_xticks([])
        ax.set_yticks([])
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)

    def plot_convergence(self, output_path: Path) -> None:
        if not self.best_fitness_history:
            LOGGER.warning("No convergence history to plot.")
            return
        generations = np.arange(1, len(self.best_fitness_history) + 1)
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(generations, self.best_fitness_history, label="Best fitness", linewidth=2)
        ax.plot(generations, self.average_fitness_history,
                label="Average fitness", linestyle="--")
        ax.set(
            xlabel="Generation",
            ylabel="Diagonal attacking pairs",
            title="Genetic algorithm convergence",
        )
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genetic algorithm N-Queens solver.")
    parser.add_argument("--size", type=int, default=8)
    parser.add_argument("--population", type=int, default=80)
    parser.add_argument("--generations", type=int, default=2000)
    parser.add_argument("--mutation-rate", type=float, default=0.20)
    parser.add_argument("--crossover-rate", type=float, default=0.90)
    parser.add_argument("--elitism", type=int, default=2)
    parser.add_argument("--tournament-size", type=int, default=3)
    parser.add_argument("--patience", type=int, default=150)
    parser.add_argument("--selection", choices=[m.value for m in SelectionMethod],
                        default=SelectionMethod.TOURNAMENT.value)
    parser.add_argument("--crossover", choices=[m.value for m in CrossoverMethod],
                        default=CrossoverMethod.PMX.value)
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("nqueens_results"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    config = GeneticAlgorithmConfig(
        population_size=args.population,
        board_size=args.size,
        mutation_rate=args.mutation_rate,
        crossover_rate=args.crossover_rate,
        max_generations=args.generations,
        elitism_count=args.elitism,
        tournament_size=args.tournament_size,
        selection_method=SelectionMethod(args.selection),
        crossover_method=CrossoverMethod(args.crossover),
        early_stopping_patience=args.patience,
        parallel_evaluation=args.parallel,
        max_workers=args.workers,
        seed=args.seed,
    )
    config.validate()
    solver = AdvancedNQueensSolver(config)
    solution, generations, elapsed = solver.solve()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    solver.plot_convergence(args.output_dir / "convergence.png")
    if solution is not None:
        solver.plot_solution(solution, args.output_dir / "solution.png")

    print("\n" + "=" * 52)
    print("N-QUEENS GENETIC ALGORITHM RESULTS")
    print("=" * 52)
    print(f"Board size:          {config.board_size}")
    print(f"Solution found:      {solution is not None}")
    print(f"Generations:         {generations}")
    print(f"Execution time:      {elapsed:.4f} seconds")
    if solution is not None:
        print(f"Solution:            {list(solution)}")
        print(f"Diagonal conflicts:  {solver.calculate_fitness(solution)}")
    else:
        print("No solution found within the configured search budget.")
    print(f"Output directory:    {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()