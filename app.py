import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="AI Movie Recommender", page_icon="🎬", layout="wide")

st.title("🎬 AI Movie Recommendation System")
st.markdown("### Discover your next favorite movie with AI")

# Load Data
@st.cache_data
def load_data():
    return pd.read_csv("movies.csv")

movies = load_data()

TMDB_API_KEY = "302cffe98c67d73a1681297485e99128"

def fetch_poster(movie_id):
    if movie_id is None or pd.isna(movie_id):
        return None
    try:
        url = f"https://api.themoviedb.org/3/movie/{int(movie_id)}?api_key={TMDB_API_KEY}"
        data = requests.get(url).json()
        if data.get('poster_path'):
            return f"https://image.tmdb.org/t/p/w500{data['poster_path']}"
    except:
        pass
    return None

# Improved Recommendation Function
def recommend(movie_title):
    # Better matching
    movie_title = movie_title.lower().strip()
    matching = movies[movies['title'].str.lower().str.contains(movie_title, case=False, na=False)]
    
    if matching.empty:
        # Try partial match
        matching = movies[movies['title'].str.lower().str.contains(movie_title.split()[0], case=False, na=False)]
        if matching.empty:
            st.error("❌ Movie not found! Try another movie.")
            return []
    
    idx = matching.index[0]
    
    # Create similarity
    cv = CountVectorizer()
    vectors = cv.fit_transform(movies['genres'].fillna(""))
    similarity = cosine_similarity(vectors)
    
    distances = similarity[idx]
    movie_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:7]
    
    return [movies.iloc[i] for i, _ in movie_list]

# UI
selected_movie = st.selectbox("Search & Select a Movie", movies['title'].values)

if st.button("🎥 Get Recommendations", type="primary", use_container_width=True):
    with st.spinner("Finding best recommendations..."):
        results = recommend(selected_movie)
        
        if results:
            st.subheader(f"Recommendations for **{selected_movie}**")
            
            cols = st.columns(3)
            for idx, movie in enumerate(results):
                with cols[idx % 3]:
                    poster = fetch_poster(movie.get('movie_id'))
                    if poster:
                        st.image(poster, use_column_width=True)
                    st.write(f"**{movie['title']}**")
                    st.caption(movie.get('genres', ''))
                    st.divider()

# Sidebar
with st.sidebar:
    st.header("About Project")
    st.write("• Content Based Filtering using Cosine Similarity")
    st.write("• TMDB API for Movie Posters")
    st.write("• Built with Streamlit")
    
    if st.button("🔄 Clear Cache"):
        st.cache_data.clear()
        st.rerun()