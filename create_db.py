import pandas as pd
import sqlite3

print("Loading Tweets.csv...")
df = pd.read_csv('data/Tweets.csv')
print(f"Dataset shape: {df.shape}")

conn = sqlite3.connect('sentiment.db')
df.to_sql('tweets', conn, if_exists='replace', index=False)
conn.close()

print("Database created: sentiment.db")
print("Sentiment counts:")
print(df['airline_sentiment'].value_counts())
