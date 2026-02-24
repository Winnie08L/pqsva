# pVSQA Implementation for Constrained COPs

This repository contains a Python implementation of the **Postprocessing Variationally Scheduled Quantum Algorithm (pVSQA)**, specifically designed to solve Constrained Combinatorial Optimization Problems (COPS).

## Overview
pVSQA is a hybrid quantum-classical algorithm that improves upon standard Variational Quantum Algorithms by incorporating a "Virtual Schedule" and classical post-processor to handle constraints more effectively. This implementation demonstrates the algorithm on a **MaxCut/Graph Partitioning Problem (GPP)**.

## Key Features
- **Variational Linear Schedule**: Optimizes the transition parameters ($s_1, s_2$) between the fluctuation and problem Hamiltonians.
- **Greedy Post-Processing (Algorithm 1)**: Classical refinement of quantum measurement results to ensure feasibility and minimize energy.
- **Renormalization (Equation 7)**: Aggregates probability distributions across feasible states and filters the top $r\%$ of solutions.

## Getting Started

### Prerequisites
- Python 3.8+
- [QuTiP](https://qutip.org/) (Quantum Toolbox in Python)
- NumPy, SciPy, NetworkX

Install dependencies:
```bash
pip install qutip numpy scipy networkx
```

### Running the Algorithm 
Execute the main script to run the optimization loop:

```bash
python main.py
```

### Implementation Details
**Quantum Backend**: Simulated using Schrödinger equation time evolution in qutip.
**Optimization**: Uses the COBYLA optimizer for parameter tuning.
**Problem Instance**: Default 4-node MaxCut instance with balanced partition constraints.


## References
This implementation is based on the paper:

"Postprocessing Variationally Scheduled Quantum Algorithm for Constrained Combinatorial Optimization Problems," T. Shirai and N. Togawa,  in IEEE Transactions on Quantum Engineering, vol. 5, pp. 1-14, 2024, Art no. 3101114, doi: 10.1109/TQE.2024.3376721.


