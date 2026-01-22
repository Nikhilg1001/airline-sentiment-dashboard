import pandas as pd
import numpy as np
import re
import seaborn as sns
import matplotlib.pyplot as plt

print("Loading data for EDA...")
df = pd.read_csv('data/Tweets.csv')

# Clean text (lowercase + remove non-letters)
df['text_clean'] = df['text'].str.lower().apply(lambda x: re.sub(r'[^a-z\s]', '', str(x)))

print("Creating visualizations...")

# 1. Sentiment Distribution
plt.figure(figsize=(8,5))
sns.countplot(x='airline_sentiment', hue='airline_sentiment', data=df, palette='viridis', legend=False)
plt.title('Sentiment Distribution (14,640 Tweets)')
plt.xlabel('Sentiment')
plt.ylabel('Count')
plt.savefig('static/sentiment_dist.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Airline Sentiment Heatmap
pivot = df.pivot_table(index='airline', columns='airline_sentiment', aggfunc='size', fill_value=0)
plt.figure(figsize=(10,6))
sns.heatmap(pivot, annot=True, cmap='Blues', fmt='d')
plt.title('Sentiment by Airline (Heatmap)')
plt.savefig('static/heatmap.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Simple Polarity Score
def simple_polarity(text):
    pos_words = ['good','great','excellent','love','happy','amazing','perfect']
    neg_words = ['bad','terrible','hate','worst','delay','horrible','awful']
    words = text.split()
    pos_count = sum(1 for w in words if w in pos_words)
    neg_count = sum(1 for w in words if w in neg_words)
    return (pos_count - neg_count) / max(len(words), 1)

df['polarity'] = df['text_clean'].apply(simple_polarity)

plt.figure(figsize=(8,5))
sns.boxplot(x='airline_sentiment', y='polarity', data=df)
plt.title('Polarity Scores by Sentiment')
plt.xlabel('Sentiment')
plt.ylabel('Polarity (Simple Word Count)')
plt.savefig('static/polarity.png', dpi=300, bbox_inches='tight')
plt.close()

print("Saved 3 plots to static/")
print("Negative tweets by airline:")
print(df[df['airline_sentiment']=='negative']['airline'].value_counts().head())
