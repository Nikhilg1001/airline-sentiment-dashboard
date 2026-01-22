import sqlite3
import pandas as pd

conn = sqlite3.connect('sentiment.db')
query = "SELECT airline_sentiment, COUNT(*) as count FROM tweets GROUP BY airline_sentiment"
result = pd.read_sql_query(query, conn)
print(result)
conn.close()
