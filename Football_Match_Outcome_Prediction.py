"""
dixon_coles_model.py

Core statistical model for football match outcome prediction using the
Poisson distribution and its Dixon-Coles extension.
"""

import pandas as pd
import numpy as np
from scipy.stats import poisson
from scipy.optimize import minimize
import pickle
from datetime import datetime
import warnings
import os
from collections import defaultdict
from itertools import combinations

# --- Configuration & Constants ---
SAVED_PARAMS_FILE = "estimated_params_cache.pkl"  # Default cache file

CALENDAR_TO_HISTORICAL_NAME_MAP = {
    # Names in la-liga-2024-UTC.csv : Names in matches.csv
    'Athletic Club': 'Ath Bilbao',
    'Real Betis': 'Betis',
    'RC Celta': 'Celta',
    'UD Las Palmas': 'Las Palmas',
    'CA Osasuna': 'Osasuna',
    'Valencia CF': 'Valencia',
    'Real Sociedad': 'Sociedad',
    'RCD Mallorca': 'Mallorca',
    'Real Valladolid CF': 'Valladolid',
    'Villarreal CF': 'Villarreal',
    'Sevilla FC': 'Sevilla',
    'FC Barcelona': 'Barcelona',
    'Getafe CF': 'Getafe',
    'RCD Espanyol de Barcelona': 'Espanol',
    'CD Leganés': 'Leganes',
    'Deportivo Alavés': 'Alaves',
    'Atlético de Madrid': 'Ath Madrid',
    'Rayo Vallecano': 'Vallecano',
    'Girona FC': 'Girona',
}

DEFAULT_XI = 0.0018
MAX_GOALS = 6
DEFAULT_SIMULATIONS = 1000

warnings.filterwarnings("ignore", category=RuntimeWarning)


def get_cache_filename(fecha_corte=None, xi_value=None):
    base_name = "estimated_params_cache"
    if fecha_corte:
        base_name += f"_{fecha_corte}"
    if xi_value is not None:
        base_name += f"_xi{xi_value:.4f}"
    return f"{base_name}.pkl"


def _tau_correction(x, y, lambda_h, mu_a, rho):
    if x == 0 and y == 0:
        return 1 - lambda_h * mu_a * rho
    elif x == 1 and y == 0:
        return 1 + lambda_h * rho
    elif x == 0 and y == 1:
        return 1 + mu_a * rho
    elif x == 1 and y == 1:
        return 1 - rho
    else:
        return 1.0


def dixon_coles_prob(x, y, lambda_h, mu_a, rho):
    if lambda_h <= 0 or mu_a <= 0:
        return 1e-10
    tau = _tau_correction(x, y, lambda_h, mu_a, rho)
    try:
        log_prob = poisson.logpmf(x, lambda_h) + poisson.logpmf(y, mu_a)
        if np.isneginf(log_prob):
            prob = 1e-10
        else:
            prob = np.exp(log_prob) * tau
    except ValueError:
        prob = 1e-10
    return max(prob, 1e-10)


def load_and_preprocess_data(
    historical_filepath,
    division_target,
    start_year,
    end_year,
    schedule_filepath=None,
    fecha_corte=None,
    calendar_name_map=CALENDAR_TO_HISTORICAL_NAME_MAP,
    log_callback=print,
):
    df_hist = None
    df_schedule_processed = pd.DataFrame()

    try:
        df_hist_raw = pd.read_csv(historical_filepath, encoding='ISO-8859-1', low_memory=False)
    except FileNotFoundError:
        return None, None, None, None
    except UnicodeDecodeError:
        try:
            df_hist_raw = pd.read_csv(historical_filepath, encoding='utf-8', low_memory=False)
        except Exception:
            return None, None, None, None
    except Exception:
        return None, None, None, None

    possible_hist_mappings = {
        'Div': ['Div', 'Division', 'League'],
        'Date': ['Date', 'MatchDate', 'DateTime'],
        'HomeTeam': ['HomeTeam', 'Home', 'HT'],
        'AwayTeam': ['AwayTeam', 'Away', 'AT'],
        'FTHG': ['FTHG', 'HG', 'HomeGoals', 'FTHome'],
        'FTAG': ['FTAG', 'AG', 'AwayGoals', 'FTAway'],
    }

    actual_hist_cols_found = {}
    missing_hist_essential = []
    for internal_name, csv_options in possible_hist_mappings.items():
        found = False
        for csv_col in csv_options:
            if csv_col in df_hist_raw.columns:
                actual_hist_cols_found[internal_name] = csv_col
                found = True
                break
        if not found and internal_name in ['Div', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']:
            missing_hist_essential.append(internal_name)

    if missing_hist_essential:
        return None, None, None, None

    hist_rename_dict = {v: k for k, v in actual_hist_cols_found.items() if k != v}
    df_hist_raw.rename(columns=hist_rename_dict, inplace=True)

    essential_cols_internal = ['Div', 'Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
    if 'Div' not in df_hist_raw.columns:
        return None, None, None, None

    df_hist_raw['Div'] = df_hist_raw['Div'].astype(str).str.strip()
    division_target_cleaned = division_target.strip()
    df_hist = df_hist_raw[df_hist_raw['Div'] == division_target_cleaned].copy()

    if not df_hist.empty:
        original_hist_dates = df_hist['Date'].copy()
        date_formats_to_try = ['%Y-%m-%d', '%d/%m/%Y', '%d/%m/%y']
        hist_date_success = False
        for fmt in date_formats_to_try:
            try:
                df_hist['Date'] = pd.to_datetime(original_hist_dates, format=fmt, errors='raise')
                hist_date_success = True
                break
            except (ValueError, TypeError):
                continue
        if not hist_date_success:
            try:
                df_hist['Date'] = pd.to_datetime(original_hist_dates, errors='coerce', dayfirst=True)
                if not df_hist['Date'].isnull().all():
                    hist_date_success = True
            except Exception:
                pass

        if not hist_date_success:
            return None, None, None, None

        df_hist['FTHG'] = pd.to_numeric(df_hist['FTHG'], errors='coerce')
        df_hist['FTAG'] = pd.to_numeric(df_hist['FTAG'], errors='coerce')
        df_hist = df_hist[essential_cols_internal].copy()
        df_hist.dropna(subset=essential_cols_internal, inplace=True)

        if not df_hist.empty:
            try:
                df_hist['FTHG'] = df_hist['FTHG'].astype(int)
                df_hist['FTAG'] = df_hist['FTAG'].astype(int)
            except ValueError:
                return None, None, None, None

            start_date = pd.Timestamp(f'{start_year}-07-01')
            end_date = pd.Timestamp(f'{end_year + 1}-06-30')
            df_hist = df_hist[(df_hist['Date'] >= start_date) & (df_hist['Date'] <= end_date)]

    if schedule_filepath:
        try:
            df_schedule_raw = pd.read_csv(schedule_filepath, encoding='utf-8', sep=None, engine='python')
        except Exception:
            schedule_filepath = None

    if schedule_filepath:
        schedule_col_map_options = {
            'HomeTeam': ['Home Team', 'Home', 'HT', 'HomeTeam'],
            'AwayTeam': ['Away Team', 'Away', 'AT', 'AwayTeam'],
            'Date': ['Date', 'DateTime', 'MatchDate'],
            'FTHG': ['HG', 'FTHG', 'HomeGoals', 'FTHome'],
            'FTAG': ['AG', 'FTAG', 'AwayGoals', 'FTAway'],
        }
        schedule_rename_dict = {}
        schedule_missing_essential = []
        actual_schedule_cols_found = {}
        for internal, options in schedule_col_map_options.items():
            found = False
            for csv_col in options:
                if csv_col in df_schedule_raw.columns:
                    schedule_rename_dict[csv_col] = internal
                    actual_schedule_cols_found[internal] = csv_col
                    found = True
                    break
            if not found and internal in ['HomeTeam', 'AwayTeam', 'Date']:
                schedule_missing_essential.append(internal)

        if schedule_missing_essential:
            schedule_filepath = None
        else:
            df_schedule = df_schedule_raw.rename(columns=schedule_rename_dict).copy()
            try:
                df_schedule['HomeTeam_Historical'] = (
                    df_schedule['HomeTeam'].astype(str).str.strip().map(calendar_name_map).fillna(df_schedule['HomeTeam'])
                )
                df_schedule['AwayTeam_Historical'] = (
                    df_schedule['AwayTeam'].astype(str).str.strip().map(calendar_name_map).fillna(df_schedule['AwayTeam'])
                )
                df_schedule['HomeTeam'] = df_schedule['HomeTeam_Historical']
                df_schedule['AwayTeam'] = df_schedule['AwayTeam_Historical']
                df_schedule.drop(columns=['HomeTeam_Historical', 'AwayTeam_Historical'], inplace=True)
            except Exception:
                schedule_filepath = None

    if schedule_filepath:
        try:
            df_schedule['Date'] = pd.to_datetime(df_schedule['Date'], errors='coerce')
            if df_schedule['Date'].isnull().all():
                raise ValueError("Generic date conversion resulted in all NaT")
        except Exception:
            original_schedule_dates = df_schedule['Date'].copy()
            schedule_date_success = False
            for fmt in ['%Y-%m-%d', '%d/%m/%Y', '%d/%m/%y', '%Y-%m-%dT%H:%M:%SZ']:
                try:
                    df_schedule['Date'] = pd.to_datetime(original_schedule_dates, format=fmt, errors='raise')
                    schedule_date_success = True
                    break
                except (ValueError, TypeError):
                    continue
            if not schedule_date_success:
                schedule_filepath = None

    if schedule_filepath:
        goals_present = 'FTHG' in df_schedule.columns and 'FTAG' in df_schedule.columns
        if goals_present:
            df_schedule['FTHG'] = pd.to_numeric(df_schedule['FTHG'], errors='coerce')
            df_schedule['FTAG'] = pd.to_numeric(df_schedule['FTAG'], errors='coerce')

        df_schedule_played = pd.DataFrame()
        if goals_present and not df_schedule.empty:
            valid_entries = df_schedule['FTHG'].notna() & df_schedule['FTAG'].notna() & df_schedule['Date'].notna()
            df_schedule_played = df_schedule[valid_entries].copy()

            if fecha_corte:
                try:
                    fecha_corte_ts = pd.Timestamp(fecha_corte)
                    if fecha_corte_ts.tz is not None:
                        fecha_corte_ts = fecha_corte_ts.tz_localize(None)
                    schedule_dates_naive = (
                        df_schedule_played['Date'].dt.tz_localize(None)
                        if df_schedule_played['Date'].dt.tz is not None
                        else df_schedule_played['Date']
                    )
                    df_schedule_filtered = df_schedule_played[schedule_dates_naive <= fecha_corte_ts]
                except ValueError:
                    df_schedule_filtered = df_schedule_played
            else:
                df_schedule_filtered = df_schedule_played

            if not df_schedule_filtered.empty:
                cols_for_concat = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
                df_schedule_processed = df_schedule_filtered[cols_for_concat].copy()
                try:
                    df_schedule_processed['FTHG'] = df_schedule_processed['FTHG'].astype(int)
                    df_schedule_processed['FTAG'] = df_schedule_processed['FTAG'].astype(int)
                    if 'Div' not in df_schedule_processed.columns:
                        df_schedule_processed['Div'] = division_target_cleaned
                except ValueError:
                    df_schedule_processed = pd.DataFrame()

    hist_exists = isinstance(df_hist, pd.DataFrame) and not df_hist.empty
    sched_exists = isinstance(df_schedule_processed, pd.DataFrame) and not df_schedule_processed.empty

    if hist_exists and sched_exists:
        common_cols = ['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG']
        if 'Div' not in df_schedule_processed.columns:
            df_schedule_processed['Div'] = division_target_cleaned
        if 'Div' not in df_hist.columns:
            df_hist['Div'] = division_target_cleaned
        df_hist_aligned = df_hist[common_cols + ['Div']]
        df_schedule_aligned = df_schedule_processed[common_cols + ['Div']]
        df_combined = pd.concat([df_hist_aligned, df_schedule_aligned], ignore_index=True)
    elif hist_exists:
        df_combined = df_hist[['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'Div']].copy()
    elif sched_exists:
        if 'Div' not in df_schedule_processed.columns:
            df_schedule_processed['Div'] = division_target_cleaned
        df_combined = df_schedule_processed[['Date', 'HomeTeam', 'AwayTeam', 'FTHG', 'FTAG', 'Div']].copy()
    else:
        return None, None, None, None

    df_combined = df_combined.sort_values(by='Date')
    df_combined.reset_index(drop=True, inplace=True)

    teams = sorted(pd.concat([df_combined['HomeTeam'], df_combined['AwayTeam']]).dropna().unique())
    if not teams:
        return None, None, None, None

    team_to_id = {team: i for i, team in enumerate(teams)}
    id_to_team = {i: team for team, i in team_to_id.items()}
    df_combined['home_id'] = df_combined['HomeTeam'].map(team_to_id)
    df_combined['away_id'] = df_combined['AwayTeam'].map(team_to_id)

    if df_combined['home_id'].isnull().any() or df_combined['away_id'].isnull().any():
        return None, None, None, None

    return df_combined, teams, team_to_id, id_to_team


def dixon_coles_log_likelihood(params, data, teams, team_to_id, xi, ref_date):
    num_teams = len(teams)
    alphas = params[:num_teams]
    betas = params[num_teams:2 * num_teams]
    gamma = params[-2]
    rho = params[-1]

    log_likelihood = 0
    for _, row in data.iterrows():
        home_team = row['HomeTeam']
        away_team = row['AwayTeam']
        home_goals = row['FTHG']
        away_goals = row['FTAG']

        home_id = team_to_id[home_team]
        away_id = team_to_id[away_team]

        lambda_h = alphas[home_id] * betas[away_id] * gamma
        mu_a = alphas[away_id] * betas[home_id]

        log_likelihood += np.log(dixon_coles_prob(home_goals, away_goals, lambda_h, mu_a, rho))

    return -log_likelihood


def estimate_parameters(data, teams, team_to_id, xi=DEFAULT_XI, fecha_corte=None,
                         initial_params_guess=None, log_callback=None):
    try:
        num_teams = len(teams)
        if initial_params_guess is None:
            initial_params = np.ones(2 * num_teams + 2)
            initial_params[-2] = 1.0  # gamma
            initial_params[-1] = 0.0  # rho
        else:
            initial_params = initial_params_guess

        bounds = [(0.1, None)] * (2 * num_teams) + [(0.1, None), (-0.1, 0.1)]

        result = minimize(
            dixon_coles_log_likelihood,
            initial_params,
            args=(data, teams, team_to_id, xi, fecha_corte),
            method='L-BFGS-B',
            bounds=bounds,
        )

        if not result.success:
            return None

        params = result.x
        alphas = params[:num_teams]
        betas = params[num_teams:2 * num_teams]
        gamma = params[-2]
        rho = params[-1]

        return {
            'alphas': alphas,
            'betas': betas,
            'gamma': gamma,
            'rho': rho,
            'xi': xi,
            'teams': teams,
            'team_to_id': team_to_id,
            'id_to_team': {v: k for k, v in team_to_id.items()},
            'ref_date': pd.Timestamp(fecha_corte) + pd.Timedelta(days=1) if fecha_corte else None,
        }

    except Exception as e:
        if log_callback:
            log_callback(f"Error estimating parameters: {e}")
        return None


def calculate_full_prob_matrix(lambda_h, mu_a, rho, max_goals=MAX_GOALS):
    prob_matrix = np.zeros((max_goals + 1, max_goals + 1))
    for i in range(max_goals + 1):
        for j in range(max_goals + 1):
            prob_matrix[i, j] = dixon_coles_prob(i, j, lambda_h, mu_a, rho)
    return prob_matrix


def calculate_outcome_probabilities(prob_matrix):
    home_win = np.sum(np.triu(prob_matrix, k=1))
    draw = np.sum(np.diag(prob_matrix))
    away_win = np.sum(np.tril(prob_matrix, k=-1))
    return home_win, draw, away_win


def load_schedule(filepath, team_to_id_map, name_mapping, log_callback=None):
    try:
        schedule_df = pd.read_csv(filepath, encoding='utf-8', sep=None, engine='python')
    except Exception:
        return None

    col_map = {
        'HomeTeam': ['Home Team', 'Home', 'HT', 'HomeTeam'],
        'AwayTeam': ['Away Team', 'Away', 'AT', 'AwayTeam'],
        'Date': ['Date', 'DateTime', 'MatchDate'],
        'FTHG': ['HG', 'FTHG', 'HomeGoals', 'FTHome'],
        'FTAG': ['AG', 'FTAG', 'AwayGoals', 'FTAway'],
    }

    rename_dict = {}
    actual_cols_found = {}
    for internal_name, csv_options in col_map.items():
        for csv_col in csv_options:
            if csv_col in schedule_df.columns:
                if csv_col != internal_name:
                    rename_dict[csv_col] = internal_name
                actual_cols_found[internal_name] = csv_col
                break

    essential_cols = ['HomeTeam', 'AwayTeam', 'Date']
    if not all(col in actual_cols_found for col in essential_cols):
        return None

    if rename_dict:
        schedule_df.rename(columns=rename_dict, inplace=True)

    try:
        schedule_df['Date'] = pd.to_datetime(schedule_df['Date'], errors='coerce')
        if schedule_df['Date'].isnull().all():
            return None
    except Exception:
        return None

    try:
        schedule_df['HomeTeam_Historical'] = schedule_df['HomeTeam'].astype(str).str.strip().map(name_mapping).fillna(schedule_df['HomeTeam'])
        schedule_df['AwayTeam_Historical'] = schedule_df['AwayTeam'].astype(str).str.strip().map(name_mapping).fillna(schedule_df['AwayTeam'])
    except Exception:
        return None

    schedule_teams_historical = pd.concat([schedule_df['HomeTeam_Historical'], schedule_df['AwayTeam_Historical']]).unique()
    if any(team not in team_to_id_map for team in schedule_teams_historical):
        return None

    try:
        schedule_df['home_id'] = schedule_df['HomeTeam_Historical'].map(team_to_id_map)
        schedule_df['away_id'] = schedule_df['AwayTeam_Historical'].map(team_to_id_map)
        if schedule_df['home_id'].isnull().any() or schedule_df['away_id'].isnull().any():
            return None
    except KeyError:
        return None

    cols_to_return = ['Date', 'HomeTeam', 'AwayTeam', 'home_id', 'away_id',
                       'HomeTeam_Historical', 'AwayTeam_Historical']
    for goal_col_internal in ['FTHG', 'FTAG']:
        if goal_col_internal in actual_cols_found and goal_col_internal in schedule_df.columns:
            try:
                schedule_df[goal_col_internal] = pd.to_numeric(schedule_df[goal_col_internal], errors='coerce')
            except Exception:
                pass
            if goal_col_internal not in cols_to_return:
                cols_to_return.append(goal_col_internal)

    final_cols_present = [col for col in cols_to_return if col in schedule_df.columns]
    return schedule_df[final_cols_present].copy()


def simulate_match_result(home_id, away_id, estimated_params, max_goals=MAX_GOALS):
    alphas = estimated_params['alphas']
    betas = estimated_params['betas']
    gamma = estimated_params['gamma']
    rho = estimated_params['rho']
    epsilon = 1e-6

    alpha_h = max(alphas[home_id], epsilon)
    alpha_a = max(alphas[away_id], epsilon)
    beta_a = max(betas[away_id], epsilon)

    lambda_h = max(alpha_h * beta_a * gamma, epsilon)
    mu_a = max(alpha_a * betas[home_id], epsilon)

    prob_matrix = calculate_full_prob_matrix(lambda_h, mu_a, rho, max_goals)
    flat_probs = prob_matrix.flatten()
    possible_scores = [(hg, ag) for hg in range(max_goals + 1) for ag in range(max_goals + 1)]

    prob_sum = sum(flat_probs)
    if abs(prob_sum - 1.0) > 1e-5:
        flat_probs /= prob_sum

    try:
        sampled_index = np.random.choice(len(possible_scores), p=flat_probs)
        sampled_score = possible_scores[sampled_index]
    except ValueError:
        sampled_score = (0, 0) if np.random.rand() < 0.5 else (1, 1)

    return sampled_score


def simulate_season(schedule_df, estimated_params, teams_in_league, log_callback=None):
    try:
        results = defaultdict(lambda: {'P': 0, 'W': 0, 'D': 0, 'L': 0, 'GF': 0, 'GA': 0, 'GD': 0})

        for _, match in schedule_df.iterrows():
            home_team = match['HomeTeam_Historical']
            away_team = match['AwayTeam_Historical']

            if home_team not in teams_in_league or away_team not in teams_in_league:
                continue

            home_id = estimated_params['team_to_id'][home_team]
            away_id = estimated_params['team_to_id'][away_team]

            home_goals, away_goals = simulate_match_result(home_id, away_id, estimated_params)

            results[home_team]['GF'] += home_goals
            results[home_team]['GA'] += away_goals
            results[away_team]['GF'] += away_goals
            results[away_team]['GA'] += home_goals

            if home_goals > away_goals:
                results[home_team]['W'] += 1
                results[away_team]['L'] += 1
            elif home_goals < away_goals:
                results[away_team]['W'] += 1
                results[home_team]['L'] += 1
            else:
                results[home_team]['D'] += 1
                results[away_team]['D'] += 1

        for team in results:
            results[team]['P'] = 3 * results[team]['W'] + results[team]['D']
            results[team]['GD'] = results[team]['GF'] - results[team]['GA']

        return dict(results)

    except Exception as e:
        if log_callback:
            log_callback(f"Error simulating season: {e}")
        return None


def run_monte_carlo_simulation(num_simulations, schedule_df, estimated_params, teams_in_league,
                                progress_queue=None, log_callback=None):
    try:
        winners = defaultdict(int)
        total_simulations = 0

        for i in range(num_simulations):
            if progress_queue and i % 100 == 0:
                progress_queue.put(int((i / num_simulations) * 100))

            season_results = simulate_season(schedule_df, estimated_params, teams_in_league)
            if season_results:
                winner = max(season_results.items(), key=lambda x: (x[1]['P'], x[1]['GD'], x[1]['GF']))[0]
                winners[winner] += 1
                total_simulations += 1

        if total_simulations > 0:
            return {team: count / total_simulations for team, count in winners.items()}

        return None

    except Exception as e:
        if log_callback:
            log_callback(f"Error running Monte Carlo simulation: {e}")
        return None