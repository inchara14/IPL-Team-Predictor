import pandas as pd
from sklearn.preprocessing import MinMaxScaler

# Load ball-by-ball data
bxb = pd.read_csv('data/master_ball_by_ball.csv')

# Precompute some columns for efficiency
bxb['is_boundary'] = bxb['Batter Runs'] == 4
bxb['is_six'] = bxb['Batter Runs'] == 6
bxb['is_catch'] = (bxb['Method'] == 'caught') & (pd.notnull(bxb['Player Out']))
bxb['is_stumping'] = (bxb['Method'] == 'stumped') & (pd.notnull(bxb['Player Out']))
bxb['is_runout_direct'] = (bxb['Method'] == 'run out') & (pd.notnull(bxb['Player Out']))
bxb['is_wicket'] = bxb['Wicket'] if 'Wicket' in bxb.columns else 0

# Aggregate at player-match level
agg_dict = {
    'Batter Runs': 'sum',
    'Batter Balls Faced': 'sum',
    'is_boundary': 'sum',
    'is_six': 'sum',
    'is_catch': 'sum',
    'is_stumping': 'sum',
    'is_runout_direct': 'sum',
    'is_wicket': 'sum',
    'Bowler Runs Conceded': 'sum',
    'Valid Ball': 'sum',
    'Date': 'first',
    'Venue': 'first',
    'Bat First': 'first',
    'Bat Second': 'first'
}
grouped = bxb.groupby(['Batter', 'Match ID']).agg(agg_dict).reset_index()

# Calculate bonuses and points using vectorized operations
grouped['bonus_30'] = (grouped['Batter Runs'] >= 30) * 4
grouped['bonus_50'] = (grouped['Batter Runs'] >= 50) * 8
grouped['bonus_100'] = (grouped['Batter Runs'] >= 100) * 16
grouped['duck'] = ((grouped['Batter Runs'] == 0) & (grouped['Batter Balls Faced'] > 0)) * -2
grouped['sr'] = grouped['Batter Runs'] / grouped['Batter Balls Faced'] * 100
grouped['sr'] = grouped['sr'].fillna(0)
grouped['sr_bonus'] = 0
grouped.loc[(grouped['Batter Balls Faced'] >= 10) & (grouped['sr'] < 50), 'sr_bonus'] = -6
grouped.loc[(grouped['Batter Balls Faced'] >= 10) & (grouped['sr'].between(50, 59.999)), 'sr_bonus'] = -4
grouped.loc[(grouped['Batter Balls Faced'] >= 10) & (grouped['sr'].between(60, 69.999)), 'sr_bonus'] = -2

# Fielding
grouped['catch_bonus'] = (grouped['is_catch'] >= 3) * 4

# Bowling
grouped['overs_bowled'] = grouped['Valid Ball'] / 6
grouped['eco'] = grouped['Bowler Runs Conceded'] / grouped['Valid Ball'] * 6
grouped['eco'] = grouped['eco'].fillna(0)
grouped['eco_bonus'] = 0
grouped.loc[(grouped['overs_bowled'] >= 2) & (grouped['eco'] < 4), 'eco_bonus'] = 6
grouped.loc[(grouped['overs_bowled'] >= 2) & (grouped['eco'].between(4, 4.999)), 'eco_bonus'] = 4
grouped.loc[(grouped['overs_bowled'] >= 2) & (grouped['eco'].between(5, 5.999)), 'eco_bonus'] = 2
grouped.loc[(grouped['overs_bowled'] >= 2) & (grouped['eco'].between(9, 9.999)), 'eco_bonus'] = -2
grouped.loc[(grouped['overs_bowled'] >= 2) & (grouped['eco'].between(10, 10.999)), 'eco_bonus'] = -4
grouped.loc[(grouped['overs_bowled'] >= 2) & (grouped['eco'] >= 11), 'eco_bonus'] = -6

# Maidens: still needs a loop, but only for bowlers who bowled in the match
maidens = []
for idx, row in grouped.iterrows():
    bowler_group = bxb[(bxb['Bowler'] == row['Batter']) & (bxb['Match ID'] == row['Match ID'])]
    m = 0
    if not bowler_group.empty:
        for _, over_group in bowler_group.groupby('Over'):
            if over_group['Runs From Ball'].sum() == 0:
                m += 1
    maidens.append(m)
grouped['maidens'] = maidens

# Bowling bonuses
grouped['wickets_bonus'] = 0
grouped.loc[grouped['is_wicket'] == 3, 'wickets_bonus'] = 4
grouped.loc[grouped['is_wicket'] == 4, 'wickets_bonus'] = 8
grouped.loc[grouped['is_wicket'] >= 5, 'wickets_bonus'] = 16
grouped['maiden_bonus'] = grouped['maidens'] * 12

# Fielding points
grouped['field_points'] = grouped['is_catch'] * 8 + grouped['catch_bonus'] + grouped['is_stumping'] * 12 + grouped['is_runout_direct'] * 12

# Batting points
grouped['bat_points'] = (
    grouped['Batter Runs'] * 1 +
    grouped['is_boundary'] * 1 +
    grouped['is_six'] * 2 +
    grouped['bonus_30'] + grouped['bonus_50'] + grouped['bonus_100'] +
    grouped['duck'] + grouped['sr_bonus']
)

# Bowling points
grouped['bowl_points'] = (
    grouped['is_wicket'] * 25 +
    grouped['wickets_bonus'] +
    grouped['maiden_bonus'] +
    grouped['eco_bonus']
)

# Total
grouped['fantasy_points'] = grouped['bat_points'] + grouped['bowl_points'] + grouped['field_points']

# Batting average: runs per match (since per match, this is just runs)
grouped['batting_avg'] = grouped['Batter Runs']
# Bowling average: runs conceded per wicket (if wickets > 0)
grouped['bowling_avg'] = grouped['Bowler Runs Conceded'] / grouped['is_wicket'].replace(0, pd.NA)
grouped['bowling_avg'] = grouped['bowling_avg'].fillna(0)

# Prepare output DataFrame
features_df = grouped.rename(columns={
    'Batter': 'Player',
    'Batter Runs': 'runs',
    'Batter Balls Faced': 'balls',
    'is_boundary': 'boundaries',
    'is_six': 'sixes',
    'is_wicket': 'wickets'
})[
    ['Player', 'Match ID', 'Date', 'Venue',
     'Bat First', 'runs', 'balls', 'boundaries', 'sixes', 'sr', 'wickets',
     'maidens', 'overs_bowled', 'eco', 'batting_avg', 'bowling_avg', 'fantasy_points']
].copy()

# Normalize features
feature_cols = ['runs', 'balls', 'sr', 'wickets', 'eco', 'batting_avg', 'bowling_avg', 'fantasy_points']
scaler = MinMaxScaler()
features_df[[f + '_norm' for f in feature_cols]] = scaler.fit_transform(features_df[feature_cols])

features_df.to_csv('data/player_match_features_normalized.csv', index=False)

print(features_df.head())