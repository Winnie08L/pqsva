import numpy as np
from scipy.optimize import minimize
from typing import Callable, List, Tuple

def optimize_schedule(
    objective_function: Callable[[List[float]], float],
    initial_parameters: List[float],
    method: str = "COBYLA", 
    bounds: List[Tuple[float, float]] = None
) -> Tuple[List[float], float]:
    """
    Optimizes the schedule function parameters to minimize the energy expectation.
    
    Args:
        objective_function: Function that takes [s1, s2] and returns Energy.
        initial_parameters: Initial guess for [s1, s2].
        method: Optimization method (default: COBYLA, or Powell, etc).
        bounds: Bounds for parameters (e.g., [(0,1), (0,1)]).
        
    Returns:
        (optimized_parameters, minimum_energy)
    """
    
    print(f"Starting classical optimization using {method}...")
    
    # Callback to track progress (optional)
    def callback(xk):
        print(f"Current parameters: {xk}")
        
    result = minimize(
        objective_function,
        initial_parameters,
        method=method,
        bounds=bounds,
        tol=1e-4,
        options={'maxiter': 50, 'disp': True}
    )
    
    if not result.success:
        print(f"Optimization warning: {result.message}")
        
    return result.x.tolist(), result.fun
