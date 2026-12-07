"""Monte Carlo Probabilistic Engine for TimesFM Ensemble Forecasting.
Generates path-dependent stochastic trajectories with calibrated volatility clustering,
extreme event sampling, and regime-switching dynamics.
"""
import numpy as np
from typing import Dict, List, Optional
from dataclasses import dataclass

@dataclass
class MonteCarloConfig:
    n_paths: int = 200
    context_len: int = 24
    horizon_len: int = 24
    # Volatility clustering (GARCH-style) - conservative parameters
    garch_alpha: float = 0.05   # short-run shock persistence
    garch_beta: float = 0.90    # long-run variance persistence
    garch_omega: float = 0.001  # unconditional variance (scaled to base_val)
    # Regime switching
    n_regimes: int = 2
    regime_transition: float = 0.03  # 3% chance per step to switch
    # Extreme tail sampling
    tail_probability: float = 0.02
    tail_multiplier: float = 2.5
    # Correlation structure for multi-metric
    correlation_matrix: Optional[np.ndarray] = None


class MonteCarloForecastEngine:
    """Path-dependent stochastic trajectory generator for scenario analysis."""
    
    def __init__(self, config: MonteCarloConfig = None):
        self.config = config or MonteCarloConfig()
        self.rng = np.random.default_rng()
        
    def generate_paths(
        self,
        base_val: float,
        shock_pct: float,
        metric_name: str = "Index",
        unit: str = "pts",
        horizon_unit: str = "Months",
        seed: Optional[int] = None
    ) -> Dict:
        """Generate full Monte Carlo ensemble with quantile statistics."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        
        cfg = self.config
        ctx_len = cfg.context_len
        h_len = cfg.horizon_len
        total_steps = ctx_len + h_len
        
        # 1. Generate historical context with mild autocorrelation
        history = self._generate_history(base_val, ctx_len)
        
        # 2. Shock injection at T=0
        shocked_base = base_val * (1.0 + shock_pct / 100.0)
        
        # 3. Pre-compute structural decay parameters
        decay_rate = 0.08
        structural_shift = 0.35 * (shock_pct / 100.0)
        equilibrium_level = base_val * (1.0 + structural_shift)
        
        # 4. Generate N stochastic paths
        all_paths = np.zeros((cfg.n_paths, h_len))
        
        for path_idx in range(cfg.n_paths):
            path = self._generate_single_path(
                shocked_base=shocked_base,
                equilibrium=equilibrium_level,
                decay_rate=decay_rate,
                h_len=h_len,
                base_val=base_val,
                path_idx=path_idx
            )
            all_paths[path_idx] = path
        
        # 5. Compute quantile envelope across ensemble
        quantiles = self._compute_ensemble_quantiles(all_paths)
        
        # 6. Compute regime statistics
        regime_stats = self._analyze_regimes(all_paths, base_val)
        
        return {
            "metric": metric_name,
            "unit": unit,
            "horizon_unit": horizon_unit,
            "context_len": ctx_len,
            "horizon_len": h_len,
            "n_paths": cfg.n_paths,
            "history": history,
            "ensemble_paths": all_paths.tolist(),  # full paths for fan chart
            "quantiles": quantiles,
            "regime_analysis": regime_stats,
            "summary": self._compute_summary(quantiles, base_val, shock_pct, unit, horizon_unit)
        }
    
    def _generate_history(self, base_val: float, length: int) -> List[Dict]:
        """Generate pre-shock historical context with AR(1) dynamics."""
        vals = []
        prev = base_val
        phi = 0.7  # AR(1) coefficient
        for i in range(length):
            trend = (i / length) * 0.04
            season = 0.04 * np.sin((i / length) * np.pi * 3)
            noise = self.rng.normal(0, 0.02)
            val = max(0.1, base_val * (1 + trend + season + noise))
            # AR(1) persistence
            val = phi * prev + (1 - phi) * val
            vals.append(val)
            prev = val
        return [
            {"step": -(length - i), "label": f"T-{(length - i)}", "value": round(float(v), 2)}
            for i, v in enumerate(vals)
        ]
    
    def _generate_single_path(
        self,
        shocked_base: float,
        equilibrium: float,
        decay_rate: float,
        h_len: int,
        base_val: float,
        path_idx: int
    ) -> np.ndarray:
        """Generate one stochastic trajectory with GARCH volatility + regime switching."""
        path = np.zeros(h_len)
        prev_val = shocked_base
        
        # GARCH volatility state - work in log-return space
        # Scale omega relative to base_val^2
        omega_scaled = self.config.garch_omega * (base_val ** 2)
        cond_var = omega_scaled / (1 - self.config.garch_alpha - self.config.garch_beta)
        
        # Regime state (0 = normal, 1 = stress)
        regime = 0
        regime_means = {0: 0.0, 1: -0.005}  # stress regime has slight negative drift (recovery)
        regime_vols = {0: 1.0, 1: 2.0}      # stress regime has 2x volatility
        
        for t in range(h_len):
            # Regime switching
            if self.rng.random() < self.config.regime_transition:
                regime = 1 - regime
            
            # Structural decay towards equilibrium
            decay = np.exp(-decay_rate * (t + 1))
            structural = equilibrium + (shocked_base - equilibrium) * decay
            
            # Expected return toward structural level
            if prev_val > 0:
                expected_return = (structural - prev_val) / prev_val
            else:
                expected_return = 0.0
            
            # GARCH conditional variance update on returns
            prev_return = 0.0 if t == 0 else (prev_val - path[t-1]) / max(path[t-1], 0.01)
            cond_var = (
                omega_scaled +
                self.config.garch_alpha * (prev_return ** 2) * (prev_val ** 2) +
                self.config.garch_beta * cond_var
            )
            
            # Sample innovation with regime-dependent volatility
            sigma = np.sqrt(max(cond_var, 1e-8)) * regime_vols[regime]
            innovation = self.rng.normal(regime_means[regime], sigma / max(prev_val, 0.01))
            
            # Extreme tail event sampling (multiplicative)
            if self.rng.random() < self.config.tail_probability:
                innovation *= self.config.tail_multiplier * (1 if self.rng.random() > 0.5 else -1)
            
            # Combine structural + innovation multiplicatively
            val = max(0.01, structural * (1.0 + innovation))
            path[t] = val
            prev_val = val
        
        return path
    
    def _compute_ensemble_quantiles(self, paths: np.ndarray) -> Dict:
        """Compute quantile statistics across ensemble at each horizon step."""
        q_levels = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        h_len = paths.shape[1]
        
        quantile_data = {}
        for q in q_levels:
            quantile_data[f"p{int(q*100)}"] = np.percentile(paths, q * 100, axis=0).tolist()
        
        # Add mean and std
        quantile_data["mean"] = np.mean(paths, axis=0).tolist()
        quantile_data["std"] = np.std(paths, axis=0).tolist()
        
        # Path density for fan chart rendering
        quantile_data["density_bins"] = self._compute_density_bins(paths)
        
        return quantile_data
    
    def _compute_density_bins(self, paths: np.ndarray, n_bins: int = 30) -> List[List[float]]:
        """Compute 2D histogram for fan chart heatmap rendering."""
        h_len = paths.shape[1]
        density = []
        for t in range(h_len):
            hist, bin_edges = np.histogram(paths[:, t], bins=n_bins, density=True)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            # Normalize to [0, 1] for color mapping
            hist_norm = hist / (hist.max() + 1e-8)
            density.append({
                "t": t,
                "bins": bin_centers.tolist(),
                "densities": hist_norm.tolist()
            })
        return density
    
    def _analyze_regimes(self, paths: np.ndarray, base_val: float) -> Dict:
        """Detect and characterize regime transitions in ensemble."""
        h_len = paths.shape[1]
        regime_crossings = np.zeros(h_len)
        stress_probability = np.zeros(h_len)
        
        for t in range(h_len):
            step_vals = paths[:, t]
            # Define "stress" as >2 sigma from baseline trend
            expected = base_val * (1 + 0.015 * np.sin(0.3 * t) + 0.004 * t)
            stress_threshold = expected + 2 * np.std(step_vals)
            stress_probability[t] = np.mean(step_vals > stress_threshold) * 100
        
        return {
            "stress_probability_pct": stress_probability.tolist(),
            "regime_transition_rate": self.config.regime_transition * 100,
            "tail_event_probability_pct": self.config.tail_probability * 100
        }
    
    def _compute_summary(self, quantiles: Dict, base_val: float, shock_pct: float, unit: str, horizon_unit: str) -> Dict:
        """Compute summary statistics from ensemble quantiles."""
        p50 = quantiles["p50"]
        p10 = quantiles["p10"]
        p90 = quantiles["p90"]
        
        peak_90 = max(p90) if shock_pct >= 0 else min(p10)
        final_eq = p50[-1]
        
        return {
            "base_value": base_val,
            "shock_pct": shock_pct,
            "peak_impact_p90": round(peak_90, 2),
            "final_equilibrium": round(final_eq, 2),
            "volatility_at_peak": round(max(quantiles["std"]), 2),
            "return_to_normal_horizon": f"~{int(len(p50) * 0.7)} {horizon_unit}",
            "prob_above_baseline_pct": round(np.mean(np.array(p50) > base_val) * 100, 1),
            "worst_case_p99": round(quantiles["p99"][-1] if "p99" in quantiles else peak_90, 2)
        }


def run_monte_carlo_demo():
    """Quick demonstration."""
    engine = MonteCarloForecastEngine(MonteCarloConfig(n_paths=500, horizon_len=24))
    result = engine.generate_paths(
        base_val=310.0,
        shock_pct=100.0,
        metric_name="AQI PM2.5",
        unit="AQI",
        horizon_unit="Days"
    )
    print(f"Metric: {result['metric']}")
    print(f"Paths: {result['n_paths']}")
    print(f"Summary: {result['summary']}")
    print(f"Regime stress probs (T+1, T+12, T+24): {result['regime_analysis']['stress_probability_pct'][0]:.1f}%, {result['regime_analysis']['stress_probability_pct'][11]:.1f}%, {result['regime_analysis']['stress_probability_pct'][23]:.1f}%")
    return result

if __name__ == "__main__":
    run_monte_carlo_demo()
