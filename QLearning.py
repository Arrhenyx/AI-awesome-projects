"""GridWorld MDP solved with Value Iteration and Policy Iteration.

Every non-zero grid cell is terminal. Its reward is received on entry;
terminal-state value is zero, so terminal rewards are not double-counted.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

State = tuple[int, int]
FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class MDPConfig:
    gamma: float = 0.9
    living_reward: float = -0.01
    intended_probability: float = 0.8
    clockwise_probability: float = 0.1
    counterclockwise_probability: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must be in [0, 1).")
        probabilities = (self.intended_probability, self.clockwise_probability,
                         self.counterclockwise_probability)
        if any(p < 0.0 for p in probabilities) or not np.isclose(sum(probabilities), 1.0):
            raise ValueError("Transition probabilities must be non-negative and sum to 1.")


class GridWorld:
    ACTIONS: Final[dict[int, str]] = {0: "UP", 1: "RIGHT", 2: "DOWN", 3: "LEFT"}
    ACTION_SYMBOLS: Final[tuple[str, ...]] = ("↑", "→", "↓", "←")
    ACTION_OFFSETS: Final[tuple[int, ...]] = (0, 1, -1)

    def __init__(self, config: MDPConfig | None = None) -> None:
        self.config = config or MDPConfig()
        self.grid: FloatArray = np.array([
            [0, -1, 0, 10, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 10],
        ], dtype=np.float64)
        self.rows, self.cols = self.grid.shape
        self.terminal_mask = self.grid != 0
        self.non_terminal_states: tuple[State, ...] = tuple(
            (r, c) for r in range(self.rows) for c in range(self.cols)
            if not self.terminal_mask[r, c]
        )

    def validate_state(self, state: State) -> None:
        r, c = state
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            raise ValueError(f"State is outside the grid: {state}")

    def step(self, state: State, action: int) -> State:
        self.validate_state(state)
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")
        r, c = state
        if action == 0:
            return max(0, r - 1), c
        if action == 1:
            return r, min(self.cols - 1, c + 1)
        if action == 2:
            return min(self.rows - 1, r + 1), c
        return r, max(0, c - 1)

    def is_terminal(self, state: State) -> bool:
        self.validate_state(state)
        return bool(self.terminal_mask[state])

    def transition_outcomes(self, state: State, action: int) -> tuple[tuple[float, State], ...]:
        if action not in self.ACTIONS:
            raise ValueError(f"Invalid action: {action}")
        if self.is_terminal(state):
            return ((1.0, state),)
        probabilities = (self.config.intended_probability,
                         self.config.clockwise_probability,
                         self.config.counterclockwise_probability)
        outcomes = []
        for probability, offset in zip(probabilities, self.ACTION_OFFSETS):
            if probability:
                next_action = (action + offset) % len(self.ACTIONS)
                outcomes.append((probability, self.step(state, next_action)))
        return tuple(outcomes)

    def reward(self, next_state: State) -> float:
        self.validate_state(next_state)
        return float(self.grid[next_state] + self.config.living_reward)


class MDPSolver:
    def __init__(self, env: GridWorld) -> None:
        self.env = env

    def action_value(self, values: FloatArray, state: State, action: int) -> float:
        total = 0.0
        for probability, next_state in self.env.transition_outcomes(state, action):
            # Terminal reward is paid on entry; no value is accumulated afterward.
            future = 0.0 if self.env.is_terminal(next_state) else values[next_state]
            total += probability * (self.env.reward(next_state) + self.env.config.gamma * future)
        return total

    def _greedy_action(self, values: FloatArray, state: State) -> int:
        q = [self.action_value(values, state, a) for a in self.env.ACTIONS]
        return int(np.argmax(q))

    def _extract_policy(self, values: FloatArray) -> IntArray:
        policy = np.zeros(self.env.grid.shape, dtype=np.int64)
        for state in self.env.non_terminal_states:
            policy[state] = self._greedy_action(values, state)
        return policy

    def value_iteration(self, max_iterations: int = 10_000,
                        tolerance: float = 1e-8) -> tuple[FloatArray, IntArray, int]:
        if max_iterations <= 0 or tolerance <= 0:
            raise ValueError("max_iterations and tolerance must be positive.")
        values = np.zeros_like(self.env.grid, dtype=np.float64)
        for iteration in range(1, max_iterations + 1):
            updated = values.copy()
            delta = 0.0
            for state in self.env.non_terminal_states:
                best = max(self.action_value(values, state, a) for a in self.env.ACTIONS)
                updated[state] = best
                delta = max(delta, abs(best - values[state]))
            values = updated
            if delta < tolerance:
                return values, self._extract_policy(values), iteration
        raise RuntimeError("Value Iteration did not converge within max_iterations.")

    def _evaluate_policy(self, policy: IntArray, values: FloatArray,
                         tolerance: float, max_iterations: int) -> FloatArray:
        for _ in range(max_iterations):
            updated = values.copy()
            delta = 0.0
            for state in self.env.non_terminal_states:
                value = self.action_value(values, state, int(policy[state]))
                updated[state] = value
                delta = max(delta, abs(value - values[state]))
            values = updated
            if delta < tolerance:
                return values
        raise RuntimeError("Policy evaluation did not converge; increase max_eval_iterations.")

    def policy_iteration(self, max_iterations: int = 1_000,
                         evaluation_tolerance: float = 1e-10,
                         max_eval_iterations: int = 10_000
                         ) -> tuple[FloatArray, IntArray, int]:
        if max_iterations <= 0 or evaluation_tolerance <= 0 or max_eval_iterations <= 0:
            raise ValueError("Policy-iteration limits and tolerance must be positive.")
        values = np.zeros_like(self.env.grid, dtype=np.float64)
        policy = np.zeros(self.env.grid.shape, dtype=np.int64)
        for iteration in range(1, max_iterations + 1):
            values = self._evaluate_policy(policy, values, evaluation_tolerance,
                                           max_eval_iterations)
            stable = True
            for state in self.env.non_terminal_states:
                best_action = self._greedy_action(values, state)
                if policy[state] != best_action:
                    policy[state] = best_action
                    stable = False
            if stable:
                return values, policy, iteration
        raise RuntimeError("Policy Iteration did not converge within max_iterations.")


@dataclass(frozen=True)
class SimulationResult:
    mean_reward: float
    std_reward: float
    mean_steps: float
    terminal_rate: float


class Simulator:
    def __init__(self, env: GridWorld) -> None:
        self.env = env

    def simulate(self, policy: IntArray, episodes: int = 1_000,
                 max_steps: int = 200, seed: int = 42) -> SimulationResult:
        if policy.shape != self.env.grid.shape:
            raise ValueError("Policy shape must match the environment grid.")
        if episodes <= 0 or max_steps <= 0:
            raise ValueError("episodes and max_steps must be positive.")
        rng = np.random.default_rng(seed)
        probs = (self.env.config.intended_probability,
                 self.env.config.clockwise_probability,
                 self.env.config.counterclockwise_probability)
        offsets = self.env.ACTION_OFFSETS
        rewards = np.zeros(episodes, dtype=np.float64)
        steps = np.zeros(episodes, dtype=np.int64)
        terminated = 0
        for episode in range(episodes):
            state = self.env.non_terminal_states[int(rng.integers(len(self.env.non_terminal_states)))]
            for step_index in range(1, max_steps + 1):
                intended = int(policy[state])
                outcome = int(rng.choice(3, p=probs))
                actual_action = (intended + offsets[outcome]) % 4
                state = self.env.step(state, actual_action)
                rewards[episode] += self.env.reward(state)
                if self.env.is_terminal(state):
                    terminated += 1
                    steps[episode] = step_index
                    break
            else:
                steps[episode] = max_steps
        return SimulationResult(float(rewards.mean()), float(rewards.std()),
                               float(steps.mean()), terminated / episodes)

    def print_policy(self, policy: IntArray) -> None:
        for r in range(self.env.rows):
            row = []
            for c in range(self.env.cols):
                if self.env.terminal_mask[r, c]:
                    row.append(f"{self.env.grid[r, c]:g}")
                else:
                    row.append(self.env.ACTION_SYMBOLS[int(policy[r, c])])
            print(" ".join(f"{cell:>2}" for cell in row))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare GridWorld MDP algorithms.")
    parser.add_argument("--episodes", type=int, default=1_000)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--living-reward", type=float, default=-0.01)
    parser.add_argument("--tolerance", type=float, default=1e-8)
    args = parser.parse_args()
    if args.episodes <= 0 or args.max_steps <= 0:
        parser.error("--episodes and --max-steps must be positive.")

    env = GridWorld(MDPConfig(gamma=args.gamma, living_reward=args.living_reward))
    solver, simulator = MDPSolver(env), Simulator(env)
    vi_values, vi_policy, vi_count = solver.value_iteration(tolerance=args.tolerance)
    pi_values, pi_policy, pi_count = solver.policy_iteration()

    # Same seed pairs start states and random transition draws across policies.
    vi_result = simulator.simulate(vi_policy, args.episodes, args.max_steps, args.seed)
    pi_result = simulator.simulate(pi_policy, args.episodes, args.max_steps, args.seed)

    print("=" * 72, "\nGRIDWORLD: VALUE ITERATION VS. POLICY ITERATION", "\n" + "=" * 72)
    print(f"\nValue Iteration converged in {vi_count} iterations.")
    print("Value function:\n", np.round(vi_values, 3), "\nPolicy:")
    simulator.print_policy(vi_policy)
    print(f"\nPolicy Iteration converged in {pi_count} iterations.")
    print("Value function:\n", np.round(pi_values, 3), "\nPolicy:")
    simulator.print_policy(pi_policy)

    print("\nMonte Carlo evaluation (same random seed for both policies)")
    print(f"{'Algorithm':<20} {'Mean reward':>13} {'Std reward':>12} "
          f"{'Mean steps':>12} {'Terminal rate':>15}")
    for name, result in (("Value Iteration", vi_result), ("Policy Iteration", pi_result)):
        print(f"{name:<20} {result.mean_reward:>13.4f} {result.std_reward:>12.4f} "
              f"{result.mean_steps:>12.2f} {result.terminal_rate:>14.2%}")

    non_terminal = ~env.terminal_mask
    same_policy = np.array_equal(vi_policy[non_terminal], pi_policy[non_terminal])
    max_value_diff = float(np.max(np.abs(vi_values[non_terminal] - pi_values[non_terminal])))
    print(f"\nPolicies identical on non-terminal states: {same_policy}")
    print(f"Maximum value-function difference: {max_value_diff:.3e}")


if __name__ == "__main__":
    main()
