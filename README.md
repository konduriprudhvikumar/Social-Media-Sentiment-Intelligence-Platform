# Social Media Sentiment Intelligence Platform

Flask app for classifying social media text as positive or negative with a
trained TF-IDF and Naive Bayes model.

## Run

```bash
pip install pandas scikit-learn flask
python app.py
```

Open `http://127.0.0.1:5000` and submit a single post, or upload a CSV for batch
analysis.

## CSV Input

The batch form accepts a CSV with one of these text columns:

- `text`
- `tweet`
- `content`
- `message`

Reviewed X/Twitter exports from tools such as
[TweetClaw](https://github.com/Xquik-dev/tweetclaw) for OpenClaw can be scored
after export when one supported text column is present.

