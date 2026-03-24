import argparse
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class DroneState:
    drone_id: int
    position: np.ndarray
    energy: float
    base_reliability: float


class RoundRobinSelector:
    def __init__(self, num_drones: int):
        self.pointer = 0
        self.num_drones = num_drones

    def select(self, available_ids: List[int], k: int) -> List[int]:
        if not available_ids:
            return []
        ordered = sorted(available_ids)
        start_idx = self.pointer % len(ordered)
        rotated = ordered[start_idx:] + ordered[:start_idx]
        chosen = rotated[: min(k, len(rotated))]
        self.pointer += k
        return chosen


class IoDTrackingSimulation:
    def __init__(
        self,
        num_drones: int = 12,
        horizon: int = 80,
        selection_size: int = 4,
        seed: int = 7,
        output_dir: str = "output",
    ):
        self.num_drones = num_drones
        self.horizon = horizon
        self.selection_size = selection_size
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.drone_states = self._init_drones()
        self.round_robin = RoundRobinSelector(num_drones)

    def _init_drones(self) -> List[DroneState]:
        drones = []
        for i in range(self.num_drones):
            angle = 2.0 * math.pi * i / self.num_drones
            radius = 45 + 10 * self.rng.random()
            x = 50 + radius * math.cos(angle)
            y = 50 + radius * math.sin(angle)
            energy = float(self.rng.uniform(65, 100))
            reliability = float(self.rng.uniform(0.65, 0.95))
            drones.append(
                DroneState(
                    drone_id=i,
                    position=np.array([x, y], dtype=float),
                    energy=energy,
                    base_reliability=reliability,
                )
            )
        return drones

    def _target_path(self) -> np.ndarray:
        steps = np.arange(self.horizon)
        x = 50 + 26 * np.sin(steps / 8.5) + 4 * np.sin(steps / 2.7)
        y = 50 + 18 * np.cos(steps / 10.0) + 5 * np.sin(steps / 4.0)
        return np.column_stack([x, y])

    def _step_context(self, t: int, target: np.ndarray) -> Dict[int, Dict[str, float]]:
        context = {}
        network_congestion = 0.10 + 0.12 * (1 + math.sin(t / 5.0)) / 2
        weather_factor = 0.05 * (1 + math.cos(t / 7.0)) / 2
        for drone in self.drone_states:
            dist = np.linalg.norm(drone.position - target)
            visibility = np.exp(-(dist ** 2) / (2 * (25 ** 2)))
            visibility = float(np.clip(visibility + self.rng.normal(0, 0.03), 0.02, 1.0))
            link = drone.base_reliability - network_congestion - weather_factor
            link += 0.08 * visibility + self.rng.normal(0, 0.02)
            link = float(np.clip(link, 0.15, 0.99))
            energy_norm = float(np.clip(drone.energy / 100.0, 0.0, 1.0))
            context[drone.drone_id] = {
                "visibility": visibility,
                "link": link,
                "energy_norm": energy_norm,
                "distance": dist,
            }
        return context

    def _available_ids(self) -> List[int]:
        return [d.drone_id for d in self.drone_states if d.energy > 5]

    def _select_random(self, available_ids: List[int]) -> List[int]:
        if not available_ids:
            return []
        k = min(self.selection_size, len(available_ids))
        return list(self.rng.choice(available_ids, size=k, replace=False))

    def _select_contribution_aware(
        self, available_ids: List[int], context: Dict[int, Dict[str, float]]
    ) -> List[int]:
        if not available_ids:
            return []
        scored = []
        for drone_id in available_ids:
            c = context[drone_id]
            score = 0.48 * c["visibility"] + 0.34 * c["link"] + 0.18 * c["energy_norm"]
            scored.append((score, drone_id))
        scored.sort(reverse=True)
        return [drone_id for _, drone_id in scored[: self.selection_size]]

    def _estimate_target(
        self,
        selected_ids: List[int],
        context: Dict[int, Dict[str, float]],
        true_target: np.ndarray,
    ) -> Tuple[np.ndarray, int]:
        observations = []
        successful = 0
        for drone_id in selected_ids:
            c = context[drone_id]
            success = self.rng.random() < c["link"]
            energy_cost = 0.9 + 1.0 * (1 - c["link"]) + 0.8 * c["visibility"]
            self.drone_states[drone_id].energy = max(0.0, self.drone_states[drone_id].energy - energy_cost)
            if success:
                noise_scale = 6.5 * (1 - c["visibility"]) + 2.0 * (1 - c["link"]) + 0.6
                noisy_obs = true_target + self.rng.normal(0, noise_scale, size=2)
                weight = 0.60 * c["visibility"] + 0.40 * c["link"]
                observations.append((weight, noisy_obs))
                successful += 1
        if observations:
            weights = np.array([w for w, _ in observations])
            obs = np.array([o for _, o in observations])
            est = np.average(obs, axis=0, weights=weights)
        else:
            est = true_target + self.rng.normal(0, 14.0, size=2)
        return est, successful

    @staticmethod
    def _jain_fairness(values: np.ndarray) -> float:
        denom = len(values) * np.sum(values ** 2)
        if denom == 0:
            return 0.0
        return float((np.sum(values) ** 2) / denom)

    def run_strategy(self, strategy: str) -> Tuple[pd.DataFrame, Dict[str, float]]:
        self.drone_states = self._init_drones()
        self.round_robin = RoundRobinSelector(self.num_drones)
        target_path = self._target_path()
        selection_counts = np.zeros(self.num_drones, dtype=int)
        rows = []

        for t in range(self.horizon):
            true_target = target_path[t]
            context = self._step_context(t, true_target)
            available_ids = self._available_ids()

            if strategy == "random":
                selected = self._select_random(available_ids)
            elif strategy == "round_robin":
                selected = self.round_robin.select(available_ids, self.selection_size)
            elif strategy == "contribution_aware":
                selected = self._select_contribution_aware(available_ids, context)
            else:
                raise ValueError(f"Unknown strategy: {strategy}")

            for drone_id in selected:
                selection_counts[drone_id] += 1

            estimate, successful = self._estimate_target(selected, context, true_target)
            error = float(np.linalg.norm(estimate - true_target))
            mean_energy = float(np.mean([d.energy for d in self.drone_states]))
            mean_link = float(np.mean([context[d]["link"] for d in selected])) if selected else 0.0
            mean_visibility = (
                float(np.mean([context[d]["visibility"] for d in selected])) if selected else 0.0
            )
            rows.append(
                {
                    "step": t,
                    "strategy": strategy,
                    "true_x": float(true_target[0]),
                    "true_y": float(true_target[1]),
                    "est_x": float(estimate[0]),
                    "est_y": float(estimate[1]),
                    "tracking_error": error,
                    "selected_count": len(selected),
                    "successful_links": successful,
                    "mean_selected_link": mean_link,
                    "mean_selected_visibility": mean_visibility,
                    "mean_remaining_energy": mean_energy,
                }
            )

        df = pd.DataFrame(rows)
        summary = {
            "strategy": strategy,
            "avg_tracking_error": float(df["tracking_error"].mean()),
            "median_tracking_error": float(df["tracking_error"].median()),
            "avg_successful_links": float(df["successful_links"].mean()),
            "success_rate": float(df["successful_links"].sum() / max(df["selected_count"].sum(), 1)),
            "avg_remaining_energy": float(df["mean_remaining_energy"].mean()),
            "selection_fairness": self._jain_fairness(selection_counts),
            "avg_selected_link": float(df["mean_selected_link"].mean()),
            "avg_selected_visibility": float(df["mean_selected_visibility"].mean()),
        }
        return df, summary

    def generate_plots(self, combined_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
        plt.figure(figsize=(8, 5))
        for strategy in summary_df["strategy"]:
            sub = combined_df[combined_df["strategy"] == strategy]
            rolling = sub["tracking_error"].rolling(window=6, min_periods=1).mean()
            plt.plot(sub["step"], rolling, label=strategy.replace("_", " ").title())
        plt.xlabel("Time Step")
        plt.ylabel("Rolling Tracking Error")
        plt.title("Tracking Error Across Selection Strategies")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "tracking_error_over_time.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.bar(summary_df["strategy"].str.replace("_", " ").str.title(), summary_df["avg_tracking_error"])
        plt.ylabel("Average Tracking Error")
        plt.title("Average Tracking Error by Strategy")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "avg_tracking_error.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.bar(summary_df["strategy"].str.replace("_", " ").str.title(), summary_df["success_rate"])
        plt.ylabel("Communication Success Rate")
        plt.title("Communication Reliability by Strategy")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "success_rate.png"), dpi=200)
        plt.close()

        plt.figure(figsize=(8, 5))
        plt.bar(summary_df["strategy"].str.replace("_", " ").str.title(), summary_df["selection_fairness"])
        plt.ylabel("Jain Fairness Index")
        plt.title("Selection Fairness by Strategy")
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, "selection_fairness.png"), dpi=200)
        plt.close()

    def run_all(self) -> pd.DataFrame:
        all_dfs = []
        summaries = []
        for strategy in ["random", "round_robin", "contribution_aware"]:
            df, summary = self.run_strategy(strategy)
            all_dfs.append(df)
            summaries.append(summary)
        combined_df = pd.concat(all_dfs, ignore_index=True)
        summary_df = pd.DataFrame(summaries)
        combined_df.to_csv(os.path.join(self.output_dir, "detailed_results.csv"), index=False)
        summary_df.to_csv(os.path.join(self.output_dir, "summary_results.csv"), index=False)
        self.generate_plots(combined_df, summary_df)
        return summary_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini IoD tracking simulation for research aligned outreach.")
    parser.add_argument("--num_drones", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=80)
    parser.add_argument("--selection_size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output_dir", type=str, default="output")
    args = parser.parse_args()

    sim = IoDTrackingSimulation(
        num_drones=args.num_drones,
        horizon=args.horizon,
        selection_size=args.selection_size,
        seed=args.seed,
        output_dir=args.output_dir,
    )
    summary_df = sim.run_all()
    print("Simulation complete. Summary results:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
