import pickle
import pandas as pd
import numpy as np


class SentimentRecommender:
    root_model_path = "models/"
    sentiment_model_file = "best_sentiment_model.pkl"
    tfidf_vectorizer_file = "tfidf.pkl"
    best_recommender_file = "best_recommendation_model.pkl"
    clean_dataframe_file = "clean_data.pkl"

    def __init__(self):
        # Load models properly
        self.sentiment_model = pickle.load(open(
            self.root_model_path + self.sentiment_model_file, 'rb'))

        self.tfidf_vectorizer = pd.read_pickle(
            self.root_model_path + self.tfidf_vectorizer_file)

        self.user_final_rating = pickle.load(open(
            self.root_model_path + self.best_recommender_file, 'rb'))

        self.cleaned_data = pickle.load(open(
            self.root_model_path + self.clean_dataframe_file, 'rb'))

    def top5_recommendations(self, user_name):
        # 1. Validate user
        if user_name not in self.user_final_rating.index:
            return {"error": f"User '{user_name}' not found"}

        # 2. Get top 20 recommended products
        top20_products = (
            self.user_final_rating.loc[user_name]
            .sort_values(ascending=False)
            .head(20)
            .index.tolist()
        )

        # 3. Filter dataframe (FIX: use self.cleaned_data)
        df_top20 = self.cleaned_data[
            self.cleaned_data["id"].isin(top20_products)
        ].copy()

        if df_top20.empty:
            return {"error": "No data found for recommended products"}

        # 4. TF-IDF transformation (FIX: variable name)
        X = self.tfidf_vectorizer.transform(
            df_top20["reviews_lemmatized"].astype(str)
        )

        # 5. Predict sentiment (FIX: use correct model)
        preds = self.sentiment_model.predict(X)

        # 6. Handle different model output formats
        if isinstance(preds[0], str):
            df_top20["positive_sentiment"] = (
                np.char.lower(preds.astype(str)) == "positive"
            ).astype(int)
        else:
            df_top20["positive_sentiment"] = preds.astype(int)

        # 7. Aggregate
        pred_df = df_top20.groupby("name").agg(
            pos_sent_count=("positive_sentiment", "sum"),
            total_sent_count=("positive_sentiment", "count")
        )

        # 8. Percentage
        pred_df["post_sent_percentage"] = np.round(
            (pred_df["pos_sent_count"] / pred_df["total_sent_count"]) * 100, 2
        )

        # 9. Top 5 products
        result_df = pred_df.sort_values(
            by="post_sent_percentage", ascending=False
        ).head(5)

        # 10. Return clean output (FIX)
        return list(result_df.reset_index()['name'])