import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import joblib
import os

# Config
TEAM = "Royal Challengers Bangalore"
MATCH_DATE = "2026-07-20"
N_RECENT = 5
MODEL_PATH = 'batting_fantasy_points_regressor.pkl'

# Load batting stats (all IPL matches)
df = pd.read_csv('data/batting_stats.csv')

# Load current squad from auction data
squad_df = pd.read_csv('data/IPLPlayerAuctionData.csv')
current_squad = squad_df[squad_df['Team'] == TEAM]['Player'].unique()

# Load player roles
profile_df = pd.read_csv('data/master_player_profile.csv')
batters = profile_df[profile_df['Role'].str.contains('Batsman|All-rounder|Wicket-keeper', case=False, na=False)]['Player'].unique()

# Only consider current squad members who are batters/all-rounders/wicket-keepers
eligible_batters = set(current_squad) & set(batters)
df = df[df['batter'].isin(eligible_batters) & (df['date'] < MATCH_DATE)]

# Add fantasy points column (simple IPL-style formula)
df['fantasy_points'] = (
    df['batter_runs'] * 1
    + (df['batter_runs'] // 50) * 8   # 8 points for every 50 runs
    + (df['batter_runs'] // 100) * 16 # 16 points for every 100 runs
    + df['strike_rate'].apply(lambda x: 4 if x >= 170 else (2 if x >= 150 else 0))  # Bonus for high SR
    # Add more rules as needed
)

# Features to use for prediction
feature_cols = ['batter_runs', 'balls_faced']
target_col = 'strike_rate'

# Train the model if not already present
MODEL_PATH = 'batting_strikerate_regressor.pkl'
if not os.path.exists(MODEL_PATH):
    print('Training batting strike rate regression model...')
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

# For each player, compute average of batting features over last N matches (across all teams)
player_features = []
for player in eligible_batters:
    p_df = df[df['batter'] == player].sort_values('date', ascending=False).head(N_RECENT)
    if not p_df.empty:
        features = {col: p_df[col].mean() for col in feature_cols}
        features['batter'] = player
        player_features.append(features)
    else:
        features = {col: 0 for col in feature_cols}
        features['batter'] = player
        player_features.append(features)
recent_df = pd.DataFrame(player_features)

if not recent_df.empty:
    # Predict strike rate for each player
    recent_df['predicted_strike_rate'] = model.predict(recent_df[feature_cols])
    # Select top 11 and sort for batting order
    xi = recent_df.sort_values('predicted_strike_rate', ascending=False).head(11)
    print(f"Recommended Batting Order for {TEAM} on {MATCH_DATE}:")
    for i, row in enumerate(xi.itertuples(), 1):
        print(f"{i}. {row.batter} (Predicted Strike Rate: {row.predicted_strike_rate:.2f})")
else:
    print("No recent data available for players.") 