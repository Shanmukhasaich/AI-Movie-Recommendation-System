import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
st.set_page_config(
    page_title="Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

st.markdown("# 🎬 AI Movie Recommendation System")
st.markdown("Get movie recommendations using Machine Learning")
# Load data
movies = pd.read_csv("movies.csv")

# Convert genres into text features
movies["genres"] = movies["genres"].fillna("")

cv = CountVectorizer()
vectors = cv.fit_transform(movies["genres"])

similarity = cosine_similarity(vectors)

# Recommendation function
def recommend(movie):
    movie = movie.lower()

    matching_movies = movies[movies["title"].str.lower().str.contains(movie)]

    if matching_movies.empty:
        return ["Movie not found"]

    movie_index = matching_movies.index[0]

    distances = similarity[movie_index]

    movie_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []


    for i in movie_list:
       movie_name = movies.iloc[i[0]].title
       genre = movies.iloc[i[0]].genres

    st.write(f"🎥 {movie_name}")
    st.caption(f"Genre: {genre}")

# Streamlit UI
st.title("🎬 Movie Recommendation System")

selected_movie = st.selectbox(
    "Select a Movie",
    movies["title"].values
)

if st.button("Recommend"):
    results = recommend(selected_movie)

    st.subheader("Recommended Movies")

    for movie in results:
        st.write(movie)