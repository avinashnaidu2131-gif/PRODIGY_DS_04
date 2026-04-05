import pandas as pd
from textblob import TextBlob
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("twitter_training.csv")

# Rename columns properly (important)
df.columns = ['ID', 'Game', 'Original_Sentiment', 'Tweet']

print(df.head())

# ---------------------------
# Sentiment Analysis
# ---------------------------
def get_sentiment(text):
    analysis = TextBlob(str(text))
    if analysis.sentiment.polarity > 0:
        return "Positive"
    elif analysis.sentiment.polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# Apply sentiment
df['Predicted_Sentiment'] = df['Tweet'].apply(get_sentiment)

# ---------------------------
# Visualization
# ---------------------------
sentiment_counts = df['Predicted_Sentiment'].value_counts()

plt.figure()
sentiment_counts.plot(kind='bar')
plt.title("Sentiment Analysis")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.savefig("sentiment_chart.png")
plt.show()

print("✅ Task 4 completed successfully!")