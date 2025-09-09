import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib
import os
import argparse

# --- CONFIG ---
DATA_PATH = 'data/match_info_data.csv'
MODEL_PATH = 'match_outcome_logreg.pkl'
N_RECENT = 5  # Number of recent matches to consider for form

# --- LOAD DATA ---
df = pd.read_csv(DATA_PATH)

def get_recent_form(team, date, n=N_RECENT):
    matches = df[((df['team1'] == team) | (df['team2'] == team)) & (df['date'] < date)]
    matches = matches.sort_values('date', ascending=False).head(n)
    if matches.empty:
        return 0.5, 0, 0  # Default win rate, avg runs scored, avg runs conceded
    win_count = (matches['winner'] == team).sum()
    win_rate = win_count / len(matches)
    # Runs scored/conceded
    runs_scored = []
    runs_conceded = []
    for _, row in matches.iterrows():
        if row['team1'] == team:
            runs_scored.append(row['win_by_runs'] if row['winner'] == team else 0)
            runs_conceded.append(row['win_by_runs'] if row['winner'] != team else 0)
        elif row['team2'] == team:
            runs_scored.append(row['win_by_wickets'] if row['winner'] == team else 0)
            runs_conceded.append(row['win_by_wickets'] if row['winner'] != team else 0)
    avg_scored = np.mean(runs_scored) if runs_scored else 0
    avg_conceded = np.mean(runs_conceded) if runs_conceded else 0
    return win_rate, avg_scored, avg_conceded

def get_head_to_head(team1, team2, date):
    h2h = df[((df['team1'] == team1) & (df['team2'] == team2)) | ((df['team1'] == team2) & (df['team2'] == team1))]
    h2h = h2h[h2h['date'] < date]
    if h2h.empty:
        return 0.5
    win_rate = (h2h['winner'] == team1).sum() / len(h2h)
    return win_rate

def get_venue_win_rate(team, venue, date):
    venue_matches = df[((df['team1'] == team) | (df['team2'] == team)) & (df['venue'] == venue) & (df['date'] < date)]
    if venue_matches.empty:
        return 0.5
    win_rate = (venue_matches['winner'] == team).sum() / len(venue_matches)
    return win_rate

def build_features(row):
    team1, team2, venue, date = row['team1'], row['team2'], row['venue'], row['date']
    t1_form, t1_scored, t1_conceded = get_recent_form(team1, date)
    t2_form, t2_scored, t2_conceded = get_recent_form(team2, date)
    h2h = get_head_to_head(team1, team2, date)
    t1_venue = get_venue_win_rate(team1, venue, date)
    t2_venue = get_venue_win_rate(team2, venue, date)
    return pd.Series({
        't1_form': t1_form,
        't2_form': t2_form,
        'h2h': h2h,
        't1_venue': t1_venue,
        't2_venue': t2_venue,
        't1_scored': t1_scored,
        't2_scored': t2_scored,
        't1_conceded': t1_conceded,
        't2_conceded': t2_conceded
    })

# --- TRAINING ---
if not os.path.exists(MODEL_PATH):
    print('Building training set...')
    features = df.apply(build_features, axis=1)
    X = features
    y = (df['winner'] == df['team1']).astype(int)  # 1 if team1 wins, 0 otherwise
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LogisticRegression()
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    print('Model trained and saved.')
    y_pred = model.predict(X_test)
    print('Validation accuracy:', accuracy_score(y_test, y_pred))
else:
    model = joblib.load(MODEL_PATH)

# --- CLI INTERFACE ---
def main():
    print("=== IPL Match Outcome Predictor ===")
    team1 = input("Enter Team 1: ").strip()
    team2 = input("Enter Team 2: ").strip()
    venue = input("Enter Venue: ").strip()
    date = input("Enter Match Date (YYYY/MM/DD): ").strip()
    row = {'team1': team1, 'team2': team2, 'venue': venue, 'date': date}
    features = build_features(row).to_frame().T
    prob = model.predict_proba(features)[0]
    print(f"Win Probability for {team1}: {prob[1]*100:.1f}%")
    print(f"Win Probability for {team2}: {prob[0]*100:.1f}%")

if __name__ == '__main__':
    main() 