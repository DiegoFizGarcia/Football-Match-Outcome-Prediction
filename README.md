# Football Match Outcome Prediction

A statistical system to predict football match results and full league standings, built for a Mathematical Modeling course project.

## Overview

This project estimates the outcome of football matches and simulates entire league seasons using two classic statistical approaches: the Poisson distribution and its refinement, the Dixon-Coles model. The system was tested on La Liga data but is designed to generalize to other leagues and datasets.

The goal is not only to predict the winner of a single match, but also to run thousands of Monte Carlo simulations of the remaining fixtures in a season to estimate each team's probability of winning the league.

## Dataset

- Source: "Club Football Match Data 2000-2025" (Kaggle, by Adam Gabor)
- Match-level data including team Elo ratings, recent form, shots, corners, cards, and betting odds
- Historical results used to train the model and a separate fixture schedule used for simulation

## Mathematical Models

**Poisson Model**

Assumes each team's goals follow an independent Poisson distribution. Expected goals (lambda) are estimated for the home and away team, and match outcome probabilities are derived from a goal-by-goal probability matrix.

**Dixon-Coles Model**

An extension of the Poisson model that corrects two of its main weaknesses: the assumption of independence between home and away goals, and the underestimation of low-scoring/draw outcomes. It introduces:

- Team-specific attack and defense strength parameters
- A home advantage parameter
- A correction factor (rho) for low-scoring results (0-0, 1-0, 0-1, 1-1)
- A time-decay function that gives more weight to recent matches

Model parameters are estimated via numerical optimization (log-likelihood minimization).

## Implementation

The system is split into two Python applications built with Tkinter:

- A single-match predictor, which outputs the probability matrix for a specific fixture
- A full-season simulator, which runs Monte Carlo simulations over the remaining fixtures to compute each team's probability of winning the league

Both tools share a common preprocessing pipeline and the Dixon-Coles parameter estimation logic, with caching support to avoid re-training on repeated runs.

## Repository Structure
'''
├── src/
│ ├── dixon_coles_model.py
│ ├── league_simulator_gui.py
│ └── match_predictor_gui.py
├── data/
├── docs/
│ ├── FinalReport.pdf
│ └── presentation.pdf
└── README.md
'''

## Tech Stack

Python, pandas, NumPy, SciPy, Tkinter

## Authors

Carlos Solera, Ruben Gutierrez, Diego Fiz, Steven Rooney Zambrano Burgos, Juan Caro




