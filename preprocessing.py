import pandas as pd

# 1. Load CSVs
df_ball_by_ball = pd.read_csv('data/ball_by_ball_ipl.csv')
df_match_info = pd.read_csv('data/match_info_data.csv')
df_season_summary = pd.read_csv('data/all_season_summary.csv')
df_auction = pd.read_csv('data/IPLPlayerAuctionData.csv')
df_sold = pd.read_csv('data/IPL_2023-22_Sold_Players.csv')

# 2. Inspect match info vs season summary
print("Match Info Columns:", df_match_info.columns.tolist())
print("Season Summary Columns:", df_season_summary.columns.tolist())
print("Match Info Sample:\n", df_match_info.head())
print("Season Summary Sample:\n", df_season_summary.head())

# 3. Standardize team and player names
# Example mapping (expand as needed)
team_name_map = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    # Add more mappings as needed
}
def standardize_team(name):
    return team_name_map.get(name, name)

# Apply to relevant columns
for df in [df_ball_by_ball, df_match_info, df_season_summary]:
    for col in df.columns:
        if 'team' in col.lower():
            df[col] = df[col].astype(str).map(standardize_team)

# 4. Merge ball-by-ball with match info
# Drop Unnamed: 0 if present
if 'Unnamed: 0' in df_ball_by_ball.columns:
    df_ball_by_ball = df_ball_by_ball.drop(columns=['Unnamed: 0'])

# Merge using correct keys
if 'Match ID' in df_ball_by_ball.columns and 'id' in df_match_info.columns:
    df_full_bxb = pd.merge(df_ball_by_ball, df_match_info, left_on='Match ID', right_on='id', how='left')
else:
    raise Exception("Cannot find common match ID column for merging.")

# 5. Create master player profile
print("Auction columns:", df_auction.columns.tolist())
print("Sold players columns:", df_sold.columns.tolist())

# Standardize columns for auction data
auction_profile = df_auction.copy()
if 'Player' not in auction_profile.columns and 'Name' in auction_profile.columns:
    auction_profile['Player'] = auction_profile['Name']
if 'Role' not in auction_profile.columns and 'Type' in auction_profile.columns:
    auction_profile['Role'] = auction_profile['Type']
if 'Nationality' not in auction_profile.columns:
    if 'Player Origin' in auction_profile.columns:
        auction_profile['Nationality'] = auction_profile['Player Origin']
    else:
        auction_profile['Nationality'] = 'Unknown'
auction_profile = auction_profile[['Player', 'Role', 'Nationality']].drop_duplicates(subset=['Player'])

# Standardize columns for sold players data
sold_profile = df_sold.copy()
if 'Player' not in sold_profile.columns and 'Name' in sold_profile.columns:
    sold_profile['Player'] = sold_profile['Name']
if 'Role' not in sold_profile.columns and 'Type' in sold_profile.columns:
    sold_profile['Role'] = sold_profile['Type']
if 'Nationality' not in sold_profile.columns:
    sold_profile['Nationality'] = 'Unknown'
sold_profile = sold_profile[['Player', 'Role', 'Nationality']].drop_duplicates(subset=['Player'])

# Combine both profiles, preferring auction data
all_players = pd.concat([auction_profile, sold_profile[~sold_profile['Player'].isin(auction_profile['Player'])]])
all_players = all_players.drop_duplicates(subset=['Player'])

df_players = all_players

# 6. Save master datasets
df_full_bxb.to_csv('data/master_ball_by_ball.csv', index=False)
df_players.to_csv('data/master_player_profile.csv', index=False)

print("Master ball-by-ball and player profile datasets created!") 