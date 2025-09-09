import pandas as pd
from datetime import datetime
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib
import os

# Config
TEAM = "Delhi Capitals"
MATCH_DATE = "2025-07-18"  # YYYY-MM-DD, set to the date of the upcoming match
N_RECENT = 5
MODEL_PATH = 'bowling_wickets_regressor.pkl'

# Load bowling stats (all IPL matches)
df = pd.read_csv('data/bowling_stats.csv')

# Load current squad from auction data
squad_df = pd.read_csv('data/IPLPlayerAuctionData.csv')
current_squad = squad_df[squad_df['Team'] == TEAM]['Player'].unique()

# Load player roles
profile_df = pd.read_csv('data/master_player_profile.csv')
bowlers = profile_df[profile_df['Role'].str.contains('Bowler|All-rounder', case=False, na=False)]['Player'].unique()

# Only consider current squad members who are bowlers/all-rounders
eligible_bowlers = set(current_squad) & set(bowlers)
df = df[df['bowler'].isin(eligible_bowlers) & (df['date'] < MATCH_DATE)]

feature_cols = ['wickets', 'balls_bowled', 'runs_conceded']
target_col = 'wickets'

# Train the model if not already present
if not os.path.exists(MODEL_PATH):
    print('Training bowling wickets regression model...')
    X = df[feature_cols]
    y = df[target_col]
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import train_test_split
    import joblib
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    joblib.dump(model, MODEL_PATH)
    print('Model trained and saved.')
else:
    import joblib
    model = joblib.load(MODEL_PATH)

player_features = []
for player in eligible_bowlers:
    p_df = df[df['bowler'] == player].sort_values('date', ascending=False).head(N_RECENT)
    if not p_df.empty:
        features = {col: p_df[col].mean() for col in feature_cols}
        features['bowler'] = player
        player_features.append(features)
    else:
        features = {col: 0 for col in feature_cols}
        features['bowler'] = player
        player_features.append(features)
recent_df = pd.DataFrame(player_features)

if not recent_df.empty:
    # Predict wickets for each player
    recent_df['predicted_wickets'] = model.predict(recent_df[feature_cols])
    # Select top 6 and sort for bowling order
    xi = recent_df.sort_values('predicted_wickets', ascending=False).head(6)
    print(f"Recommended Bowling Order for {TEAM} on {MATCH_DATE} (model-based, predicted wickets):")
    for i, row in enumerate(xi.itertuples(), 1):
        print(f"{i}. {row.bowler:25} Predicted Wickets: {row.predicted_wickets:.2f}")
else:
    print("No recent data available for players.") 