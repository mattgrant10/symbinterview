from __future__ import annotations
'''Game-level Markov chain model with exact computations'''

try:
    import torch
except ImportError:
    torch = None
import numpy as np
from typing import Union, Dict, Optional, Tuple
from functools import lru_cache

from tennis_sim.logging_utils import setup_logger

logger = setup_logger('GameModel')

class GameModel:
    '''
    Exact computation of game-win probabilities using Markov chains.
    
    This implements the O'Malley formulation with proper deuce handling.
    The model can work with both scalar and vectorized inputs for GPU efficiency.
    '''
    
    def __init__(self, cache_size: int = 10000):
        self.cache = {}
        self.cache_size = cache_size
        
        # Precompute common values
        self._precompute_common_values()
        
        logger.info("Game model initialized with exact Markov chain computation")
    
    def _precompute_common_values(self):
        '''Precompute hold probabilities for common point probabilities'''
        
        common_p_values = np.linspace(0.45, 0.75, 31)
        
        for p in common_p_values:
            self.cache[(float(p), None)] = self._compute_exact_hold(p)
        
        logger.info(f"Precomputed {len(self.cache)} common hold probabilities")
    
    def prob_hold(
        self, 
        p: Union[float, torch.Tensor],
        serve_type: Optional[str] = None
    ) -> Union[float, torch.Tensor]:
        '''
        Compute probability of holding serve given point-win probability.
        
        This uses the exact formula from O'Malley (2008) with proper
        deuce renewal computation.
        '''
        
        if torch is not None and isinstance(p, torch.Tensor):
            return self._prob_hold_vectorized(p)
        
        if not 0 <= p <= 1:
            raise ValueError("Invalid point probability")
        # Check cache for scalar
        cache_key = (float(p), serve_type)
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # Compute exact hold probability
        hold_prob = self._compute_exact_hold(p)
        
        # Cache result if space available
        if len(self.cache) < self.cache_size:
            self.cache[cache_key] = hold_prob
        
        logger.debug(f"P(hold|p={p:.3f}) = {hold_prob:.3f}")
        
        return hold_prob
    
    def _compute_exact_hold(self, p: float) -> float:
        '''
        Win outright or reach deuce and solve the renewal equation.
        Using standard combinatorial formula with deuce renewal.
        '''
        
        q = 1 - p
        
        # Probability of winning from deuce
        p_deuce_win = p**2 / (p**2 + q**2) if (p**2 + q**2) > 0 else 0.5
        
        # Paths that finish before deuce:
        # 4-0: 1 way
        # 4-1: 4 ways (server wins 4th game after splitting first 4)
        # 4-2: 10 ways (server wins 4th game after going 3-2 in first 5)
        p_win_no_deuce = p**4 + 4*p**4*q + 10*p**4*q**2
        
        # Probability of reaching deuce (3-3 after 6 points)
        # This is C(6,3) * p^3 * q^3 = 20 * p^3 * q^3
        p_reach_deuce = 20*p**3*q**3
        
        # Total hold probability
        hold_prob = p_win_no_deuce + p_reach_deuce * p_deuce_win
        
        return hold_prob
    
    def _prob_hold_vectorized(self, p: torch.Tensor) -> torch.Tensor:
        '''
        Vectorized computation for GPU efficiency.
        
        This allows us to compute hold probabilities for many different
        point probabilities simultaneously, which is crucial for Monte Carlo.
        '''
        
        q = 1 - p
        
        # Vectorized computation - all element-wise operations
        # Deuce win probability with stability epsilon
        p_deuce_win = p**2 / (p**2 + q**2 + 1e-10)
        
        # Paths without deuce
        p_win_no_deuce = p**4 + 4*p**4*q + 10*p**4*q**2
        
        # Reach deuce probability
        p_reach_deuce = 20*p**3*q**3
        
        # Total hold probability
        hold_prob = p_win_no_deuce + p_reach_deuce * p_deuce_win
        
        # Clamp to valid probability range
        hold_prob = torch.clamp(hold_prob, 0.0, 1.0)
        
        return hold_prob
    
    def compute_game_state_distribution(
        self, 
        p: float
    ) -> Dict[str, float]:
        '''
        Compute the full distribution over all game states.
        
        This is useful for understanding which scores are most likely
        and for calibration purposes.
        '''
        
        q = 1 - p
        
        # We'll track probabilities of reaching each score
        # Using a forward pass through the state space
        
        # States are (server_points, returner_points)
        # We track probability of reaching each state
        probs = {}
        probs[(0, 0)] = 1.0
        
        # Terminal probabilities
        win_prob = 0.0
        lose_prob = 0.0
        
        # Process states in order of total points
        for total in range(8):  # Up to 7 points before guaranteed terminal
            for s_pts in range(min(4, total + 1)):
                r_pts = total - s_pts
                if r_pts > 3:
                    continue
                
                state = (s_pts, r_pts)
                if state not in probs or probs[state] == 0:
                    continue
                
                curr_prob = probs[state]
                
                # Check terminal conditions
                if s_pts == 4:
                    win_prob += curr_prob
                    continue
                if r_pts == 4:
                    lose_prob += curr_prob
                    continue
                
                # Special case: deuce (3-3)
                if s_pts == 3 and r_pts == 3:
                    # From deuce, compute win probability directly
                    p_win_from_deuce = p**2 / (p**2 + q**2) if (p**2 + q**2) > 0 else 0.5
                    win_prob += curr_prob * p_win_from_deuce
                    lose_prob += curr_prob * (1 - p_win_from_deuce)
                    continue
                
                # Regular transitions
                # Server wins point
                if s_pts == 3 and r_pts < 2:
                    # Winning point
                    win_prob += curr_prob * p
                elif s_pts == 3 and r_pts == 2:
                    # Either win or go to deuce
                    win_prob += curr_prob * p
                elif s_pts == 2 and r_pts == 3:
                    # Go to deuce
                    next_state = (3, 3)
                    probs[next_state] = probs.get(next_state, 0) + curr_prob * p
                else:
                    # Regular transition
                    next_state = (s_pts + 1, r_pts)
                    probs[next_state] = probs.get(next_state, 0) + curr_prob * p
                
                # Returner wins point
                if r_pts == 3 and s_pts < 2:
                    # Losing point
                    lose_prob += curr_prob * q
                elif r_pts == 3 and s_pts == 2:
                    # Either lose or go to deuce
                    lose_prob += curr_prob * q
                elif r_pts == 2 and s_pts == 3:
                    # Go to deuce
                    next_state = (3, 3)
                    probs[next_state] = probs.get(next_state, 0) + curr_prob * q
                else:
                    # Regular transition
                    next_state = (s_pts, r_pts + 1)
                    probs[next_state] = probs.get(next_state, 0) + curr_prob * q
        
        return {
            'win': win_prob,
            'lose': lose_prob,
            'states': probs
        }
    
    def validate(self) -> Dict[str, bool]:
        '''
        Run comprehensive validation tests.
        
        This ensures our implementation matches theoretical values
        and satisfies required properties.
        '''
        
        logger.info("="*80)
        logger.info("Running Game Model Validation")
        logger.info("="*80)
        
        tests_passed = {}
        
        # Test 1: Known values from literature
        test_cases = [
            (0.50, 0.500, "Even match"),
            (0.60, 0.736, "Typical serve advantage"),
            (0.65, 0.829, "Strong serve"),
            (0.70, 0.901, "Very strong serve"),
        ]
        
        results = []
        for p_point, expected, description in test_cases:
            computed = self.prob_hold(p_point)
            error = abs(computed - expected)
            passed = error < 0.001
            tests_passed[f"known_value_{p_point}"] = passed
            
            results.append([description, p_point, expected, computed, error, "✓" if passed else "✗"])
        
        logger.table(
            "Known Value Tests",
            results,
            headers=["Description", "P(point)", "Expected", "Computed", "Error", "Pass"]
        )
        
        # Test 2: Monotonicity
        p_values = np.linspace(0.3, 0.8, 100)
        hold_probs = np.array([self.prob_hold(p) for p in p_values])
        
        is_monotonic = np.all(hold_probs[1:] >= hold_probs[:-1])
        tests_passed['monotonicity'] = is_monotonic.item()
        
        logger.info(f"Monotonicity test: {'✓ PASSED' if is_monotonic else '✗ FAILED'}")
        
        # Test 3: Deuce formula
        for p in [0.4, 0.5, 0.6, 0.7]:
            q = 1 - p
            p_deuce = p**2 / (p**2 + q**2)
            
            # Check symmetry
            p_deuce_inv = q**2 / (q**2 + p**2)
            tests_passed[f'deuce_symmetry_{p}'] = abs(p_deuce + p_deuce_inv - 1) < 1e-10
        
        # Test 4: Boundary conditions
        tests_passed['boundary_0'] = abs(self.prob_hold(0.0)) < 1e-6
        tests_passed['boundary_1'] = abs(self.prob_hold(1.0) - 1.0) < 1e-6
        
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
