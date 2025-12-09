import requests #for talkimg to the internet 
import pandas as pd #pandas needs no explanation
from datetime import datetime #for date and time manipulation

#couldnt get reddit api keys because of their new rules 
#so i will be reading json data 
def scrape_reddit_posts(sub,limit):
    # Set custom User-Agent to avoid request blocking
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/115.0.0.0 Safari/537.36',
    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
    'Accept-Language': 'en-US,en;q=0.5',
    'Referer': 'https://www.google.com/'}
    # Reddit API endpoint for new posts in a subreddit
    url = f"https://www.reddit.com/r/{sub}/new.json?limit={limit}"
    # Make the GET request to Reddit
    response = requests.get(url, headers=headers)
    # Check if successful 
    if response.status_code != 200:
        print(f"Error fetching data from Reddit: {response.status_code}")
        return pd.DataFrame()
    # Parse the JSON response
    data = response.json()
    posts = [] 
    # Iterate through each post in the response
    for item in data['data']["children"]:
        post=item["data"]
        #Converting date to be usable with finance data
        try:
            date = datetime.fromtimestamp(post['created_utc']).strftime('%Y-%m-%d')
        except:
            continue
        posts.append({"Title": post["title"],
                     "Date" : date,
                     "Selftext": post["selftext"]}
                     )
    return pd.DataFrame(posts)

# Sentiment Analysis first with vader then textblob
import vaderSentiment.vaderSentiment as vader
from textblob import TextBlob
analyser= vader.SentimentIntensityAnalyzer()

# VADER Sentiment Analysis
def sentiment_vader(text):
    score=analyser.polarity_scores(text)
    #compound score is the overall sentiment score
    return score['compound']

# TextBlob Sentiment Analysis
def sentiment_textblob(text):
    analysis=TextBlob(text)
    #getting the polarity score from -1 to 1

    return analysis.sentiment.polarity


df_reddit = scrape_reddit_posts("wallstreetbets",100)
#Applying both sentiment analysis methods to the titles of the posts
df_reddit[["Vader_Sentiment","TextBlob_Sentiment"]]=df_reddit["Title"].apply(lambda x: pd.Series([sentiment_vader(x),sentiment_textblob(x)]))


#Now to see if these can be used to predict stock prices we need stock data
import yfinance as yf
import numpy as np

#first i want the daily sentiment averages
daily_sentiment=df_reddit.groupby("Date").mean(numeric_only=True).reset_index()

#Now to get stock data
def get_stock_data(ticker,start_date,end_date):
    stock_data=yf.download(ticker,start=start_date,end=end_date)
    stock_data.reset_index(inplace=True)
    stock_data["Date"]=stock_data["Date"].dt.strftime('%Y-%m-%d')
    return stock_data

start_date = (pd.to_datetime(daily_sentiment["Date"].min()) - pd.Timedelta(days=4)).strftime('%Y-%m-%d')
end_date = datetime.now().strftime('%Y-%m-%d')
market_data = get_stock_data("SPY",start_date,end_date)

if isinstance(market_data.columns, pd.MultiIndex):
    market_data.columns = market_data.columns.get_level_values(0)

market_data["Daily_Return"]=market_data["Close"].pct_change()
#need to shift this back to account for look ahead bias
market_data["Daily_Return"]=market_data["Daily_Return"].shift(-1)
#Merging the sentiment data with the stock data
#but need to clean the market data first
market_data=market_data.reset_index()
market_data["Date"] = pd.to_datetime(market_data["Date"]).dt.strftime('%Y-%m-%d')
merged_data=pd.merge(daily_sentiment,market_data,on="Date",how="inner")
merged_data=merged_data.dropna()
print(merged_data.head())

# Correlation Analysis
print("\n--- Correlation Analysis ---")
if len(merged_data) > 2:
    # Calculate Pearson Correlation
    vader_corr = merged_data['Vader_Sentiment'].corr(merged_data['Daily_Return'])
    blob_corr = merged_data['TextBlob_Sentiment'].corr(merged_data['Daily_Return'])

    print(f"VADER Correlation:    {vader_corr:.4f}")
    print(f"TextBlob Correlation: {blob_corr:.4f}")

    # Simple Interpretation Logic
    if vader_corr > 0.1:
        print(">> Insight: Weak positive signal. Optimism may precede price rises.")
    elif vader_corr < -0.1:
        print(">> Insight: Inverse signal. High sentiment may precede a drop.")
    else:
        print(">> Insight: No significant linear correlation found (Noise).")
else:
    print("Not enough data points to calculate correlation yet.")

import matplotlib.pyplot as plt


if not merged_data.empty:
    fig, ax1 = plt.subplots(figsize=(12, 6))

    # Plot Sentiment (Left Axis)
    ax1.set_xlabel('Date')
    ax1.set_ylabel('VADER Sentiment', color='tab:blue')
    ax1.plot(merged_data['Date'], merged_data['Vader_Sentiment'], color='tab:blue', marker='o', label='VADER Score')
    ax1.tick_params(axis='y', labelcolor='tab:blue')
    ax1.axhline(0, color='grey', linestyle='--', linewidth=0.8) # Zero line for neutral

    # Create a second y-axis for Stock Price (Right Axis)
    ax2 = ax1.twinx()  
    ax2.set_ylabel('SPY Close Price ($)', color='tab:green')
    ax2.plot(merged_data['Date'], merged_data['Close'], color='tab:green', linestyle='--', label='SPY Price')
    ax2.tick_params(axis='y', labelcolor='tab:green')

    plt.title('Reddit Sentiment vs. S&P 500 Price')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
else:
    print("No data to plot.")