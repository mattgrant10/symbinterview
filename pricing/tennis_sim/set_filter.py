'''Set-level dynamic programming with server identity tracking'''

from __future__ import annotations
from collections import defaultdict
from typing import Dict, Tuple, Iterable, List, Optional
import numpy as np
try:
    import torch
except ImportError:
    torch = None

from tennis_sim.logging_utils import setup_logger

logger = setup_logger('SetModel')

# Type aliases for clarity
State = Tuple[int, int, str]  # (games_A, games_B, current_server)

# Standard set score outcomes
SCORE_KEYS: Tuple[str, ...] = (
    "6-0", "6-1", "6-2", "6-3", "6-4", "7-5", "7-6",
    "0-6", "1-6", "2-6", "3-6", "4-6", "5-7", "6-7"
)

def _is_terminal(x: int, y: int) -> bool:
    '''Check if a game score represents a terminal set state'''
    
    # Win by 2 games with at least 6
    if x >= 6 and x - y >= 2:
        return True
    if y >= 6 and y - x >= 2:
        return True
    
    # Tiebreak outcomes
    if x == 7 or y == 7:
        return True
    
    return False

class SetModel:
    '''
    Dynamic programming model for set-level probabilities.
    
    This model explicitly tracks server identity throughout the set,
    which is crucial for accurate early-set predictions.
    '''
    
    def __init__(self):
        self.cache = {}
        logger.info("Set model initialized with server-aware DP")
    
    def compute_set_distribution(
        self,
        h_A: float,
        h_B: float,
        server_starts: str = "A",
        include_tiebreak: bool = True,
        tiebreak_A: float = 0.5
    ) -> Dict[str, float]:
        '''
        Compute exact set score distribution using DP with server identity.
        
        Args:
            h_A: Probability that player A holds serve
            h_B: Probability that player B holds serve
            server_starts: Which player serves first ("A" or "B")
            include_tiebreak: Whether to model tiebreak at 6-6
            tiebreak_A: Probability A wins tiebreak
            
        Returns:
            Dictionary mapping score strings to probabilities
        '''
        
        if server_starts not in ("A", "B"):
            raise ValueError("server_starts must be A or B")
        if not all(0 <= p <= 1 for p in (h_A, h_B, tiebreak_A)):
            raise ValueError("Invalid probability")
        cache_key = (h_A, h_B, server_starts, include_tiebreak, tiebreak_A)
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        logger.debug(f"Computing set distribution: h_A={h_A:.3f}, h_B={h_B:.3f}, "
                    f"starts={server_starts}")
        
        # Initialize DP table
        # State: (games_A, games_B, current_server)
        dp = defaultdict(float)
        dp[(0, 0, server_starts)] = 1.0
        
        # Terminal score probabilities
        scores = defaultdict(float)
        
        # Process states in order of total games
        for total_games in range(13):  # Maximum 12 games before tiebreak
            for x in range(total_games + 1):
                y = total_games - x
                
                if x < 0 or y < 0:
                    continue
                
                # Process both possible server states
                for server in ['A', 'B']:
                    state = (x, y, server)
                    
                    if state not in dp or dp[state] == 0:
                        continue
                    
                    prob = dp[state]
                    
                    # Check if this is a terminal state
                    if _is_terminal(x, y):
                        scores[f"{x}-{y}"] += prob
                        continue
                    
                    # Check for tiebreak
                    if x == 6 and y == 6:
                        if include_tiebreak:
                            scores["7-6"] += prob * tiebreak_A
                            scores["6-7"] += prob * (1 - tiebreak_A)
                        else:
                            # Without tiebreak modeling, distribute equally
                            scores["7-6"] += prob * 0.5
                            scores["6-7"] += prob * 0.5
                        continue
                    
                    # Determine hold probability and next server
                    if server == 'A':
                        h_current = h_A
                        next_server = 'B'
                        
                        # A holds serve
                        next_state = (x + 1, y, next_server)
                        if _is_terminal(x + 1, y):
                            scores[f"{x + 1}-{y}"] += prob * h_current
                        else:
                            dp[next_state] += prob * h_current
                        
                        # A is broken
                        next_state = (x, y + 1, next_server)
                        if _is_terminal(x, y + 1):
                            scores[f"{x}-{y + 1}"] += prob * (1 - h_current)
                        else:
                            dp[next_state] += prob * (1 - h_current)
                    
                    else:  # server == 'B'
                        h_current = h_B
                        next_server = 'A'
                        
                        # B holds serve
                        next_state = (x, y + 1, next_server)
                        if _is_terminal(x, y + 1):
                            scores[f"{x}-{y + 1}"] += prob * h_current
                        else:
                            dp[next_state] += prob * h_current
                        
                        # B is broken
                        next_state = (x + 1, y, next_server)
                        if _is_terminal(x + 1, y):
                            scores[f"{x + 1}-{y}"] += prob * (1 - h_current)
                        else:
                            dp[next_state] += prob * (1 - h_current)
        
        # Normalize (should sum to 1 already, but ensure numerical stability)
        total = sum(scores.values())
        if total > 0:
            for key in scores:
                scores[key] /= total
        
        # Ensure all standard scores are present
        result = {k: float(scores.get(k, 0.0)) for k in SCORE_KEYS}
        
        # Cache result
        if len(self.cache) < 10000:
            self.cache[cache_key] = result
        
        # Log key probabilities
        blowout = result["6-0"] + result["6-1"] + result["6-2"]
        logger.debug(f"Blowout mass: {blowout:.3f}")
        
        return result
    
    def compute_blowout_mass(
        self,
        h_A: float,
        h_B: float,
        server_starts: str = "A"
    ) -> float:
        '''
        Compute probability of blowout (6-0, 6-1, 6-2).
        
        This is the key metric for the trading strategy.
        '''
        
        distribution = self.compute_set_distribution(h_A, h_B, server_starts)
        
        blowout_mass = (
            distribution.get("6-0", 0) +
            distribution.get("6-1", 0) +
            distribution.get("6-2", 0)
        )
        
        return blowout_mass
    
    def compute_blowout_vectorized(
        self,
        h_A: torch.Tensor,
        h_B: torch.Tensor,
        server_starts: str = "A"
    ) -> torch.Tensor:
        '''
        Vectorized computation for Monte Carlo draws.
        
        This processes multiple hold probability pairs efficiently.
        '''
        
        # Ensure tensors are on CPU for this computation
        h_A_cpu = h_A.cpu().numpy() if torch is not None and isinstance(h_A, torch.Tensor) else h_A
        h_B_cpu = h_B.cpu().numpy() if torch is not None and isinstance(h_B, torch.Tensor) else h_B
        
        h_A_cpu = np.asarray(h_A_cpu, dtype=float)
        h_B_cpu = np.asarray(h_B_cpu, dtype=float)
        
        assert h_A_cpu.shape == h_B_cpu.shape, "Hold probability arrays must have same shape"
        
        batch_size = h_A_cpu.shape[0] if h_A_cpu.ndim > 0 else 1
        h_A_cpu = h_A_cpu.reshape(-1)
        h_B_cpu = h_B_cpu.reshape(-1)
        
        blowout_probs = np.zeros(batch_size)
        
        # Process each draw
        # Note: This could be further optimized with numba or cython
        for i in range(batch_size):
            blowout_probs[i] = self.compute_blowout_mass(
                float(h_A_cpu[i]),
                float(h_B_cpu[i]),
                server_starts
            )
        
        # Convert back to tensor if input was tensor
        if torch is not None and isinstance(h_A, torch.Tensor):
            return torch.tensor(blowout_probs, device=h_A.device, dtype=h_A.dtype)
        else:
            return blowout_probs
    
    def validate(self) -> Dict[str, bool]:
        '''Validate set model with known properties'''
        
        logger.info("="*80)
        logger.info("Running Set Model Validation")
        logger.info("="*80)
        
        tests_passed = {}
        
        # Test 1: Server advantage should matter
        h_A, h_B = 0.65, 0.60
        
        blowout_A_starts = self.compute_blowout_mass(h_A, h_B, "A")
        blowout_B_starts = self.compute_blowout_mass(h_A, h_B, "B")
        
        # When A has higher hold probability and starts, blowout should be higher
        tests_passed['server_advantage'] = blowout_A_starts > blowout_B_starts
        
        logger.info(f"Server advantage test: A starts={blowout_A_starts:.3f}, "
                   f"B starts={blowout_B_starts:.3f}")
        logger.info(f"  {'✓ PASSED' if tests_passed['server_advantage'] else '✗ FAILED'}")
        
        # Test 2: Symmetry
        dist_A = self.compute_set_distribution(0.7, 0.6, "A")
        dist_B = self.compute_set_distribution(0.6, 0.7, "B")
        
        # Should be mirror images
        symmetric = abs(dist_A["6-2"] - dist_B["2-6"]) < 0.001
        tests_passed['symmetry'] = symmetric
        
        logger.info(f"Symmetry test: {'✓ PASSED' if symmetric else '✗ FAILED'}")
        
        # Test 3: Probabilities sum to 1
        for h_vals in [(0.5, 0.5), (0.7, 0.6), (0.8, 0.4)]:
            dist = self.compute_set_distribution(h_vals[0], h_vals[1], "A")
            total = sum(dist.values())
            tests_passed[f'sum_to_one_{h_vals}'] = abs(total - 1.0) < 0.001
        
        # Summary
        n_passed = sum(tests_passed.values())
        n_total = len(tests_passed)
        
        if n_passed == n_total:
            logger.info(f"✅ All {n_total} validation tests passed")
        else:
            logger.warning(f"⚠️ {n_passed}/{n_total} tests passed")
            failed = [k for k, v in tests_passed.items() if not v]
            logger.warning(f"Failed tests: {failed}")
        
        return tests_passed

# Convenience functions for backward compatibility
def set_posterior_scalar(
    hA: float,
    hB: float,
    server0: str = "A",
    include_tiebreak: bool = False,
    tiebreakA: float = 0.5,
) -> Dict[str, float]:
    '''Convenience wrapper for SetModel'''
    model = SetModel()
    return model.compute_set_distribution(hA, hB, server0, include_tiebreak, tiebreakA)

def blowout_mass_scalar(scores: Dict[str, float]) -> float:
    '''Extract blowout mass from score distribution'''
    return scores.get("6-0", 0) + scores.get("6-1", 0) + scores.get("6-2", 0)

def blowout_mass_from_h(
    hA: Iterable[float], 
    hB: Iterable[float], 
    server0: str = "A"
) -> np.ndarray:
    '''Compute blowout mass for arrays of hold probabilities'''
    model = SetModel()
    hA = np.asarray(hA, dtype=float)
    hB = np.asarray(hB, dtype=float)
    
    out = np.zeros_like(hA)
    for i in range(len(hA)):
        out[i] = model.compute_blowout_mass(hA[i], hB[i], server0)
    
    return out
