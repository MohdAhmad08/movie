import streamlit as st
import pickle
import pandas as pd
import requests
import webbrowser
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import os


# Config
st.set_page_config(page_title="Premium Movie Recommender", layout="wide")

# Data load
@st.cache_data
def load_data():
    movies = pickle.load(open("movies_dict.pkl", "rb"))

    cv = CountVectorizer(max_features=5000, stop_words="english")
    vectors = cv.fit_transform(movies["tags"]).toarray()
    similarity = cosine_similarity(vectors)

    return movies, similarity

movies, similarity = load_data()

movies.reset_index(drop=True, inplace=True)

API_KEY = "0d735e5a025430da8b1d0ddeadc8cc5e"

# ---------------------- CSS -------------------------
st.markdown("""
<style>
body { background-color: #0b0b0b; }

.header {
    font-size: 50px;
    font-weight: 900;
    text-align: center;
    background: linear-gradient(90deg, #ff0040, #ff8800);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 15px;
}

.sub-header {
    font-size: 22px;
    color: #bbbbbb;
    text-align: center;
    margin-bottom: 35px;
}

.movie-card {
    padding: 12px;
    border-radius: 20px;
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,40,80,0.3);
    transition: 0.3s;
    text-align: center;
}
.movie-card:hover {
    transform: scale(1.04);
    box-shadow: 0 0 25px #ff0040;
}

.movie-title {
    color: white;
    font-size: 17px;
    font-weight: bold;
    margin-top: 8px;
}

.cast-box {
    text-align: center;
    color: white;
    font-size: 13px;
}
.cast-img {
    border-radius: 50%;
    width: 70px;
    height: 70px;
}

/* Scrollbar Styling */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-thumb {
    background: #ff0040;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# ---------------------- HEADER -----------------------
st.markdown("<h1 class='header'>🎬 Movie Recommendations System</h1>", unsafe_allow_html=True)
st.markdown("<div class='sub-header'>AI-powered Recommendations with Trailers & Cast</div>", unsafe_allow_html=True)


# ---------------------- TMDB API HELPERS ------------------------
def fetch_movie_details(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={API_KEY}&append_to_response=videos&language=en-US"
    data = requests.get(url).json()

    poster = "https://image.tmdb.org/t/p/w500" + data.get("poster_path") if data.get("poster_path") else ""
    overview = data.get("overview", "No overview available")

    # Trailer fetch
    trailer = None
    if "videos" in data and "results" in data["videos"]:
        for vid in data["videos"]["results"]:
            if vid["type"] == "Trailer":
                trailer = f"https://www.youtube.com/watch?v={vid['key']}"
                break

    return poster, overview, trailer


def fetch_cast(movie_id):
    url = f"https://api.themoviedb.org/3/movie/{movie_id}/credits?api_key={API_KEY}"
    data = requests.get(url).json()

    cast_list = []
    for c in data.get("cast", [])[:3]:
        img = f"https://image.tmdb.org/t/p/w500{c['profile_path']}" if c.get("profile_path") else "https://via.placeholder.com/80"
        cast_list.append((c["name"], img))
    return cast_list


# ---------------------- RECOMMENDER ------------------------------
def recommend(movie):
    movie_index = movies[movies['title'] == movie].index[0]
    distances = similarity[movie_index]
    movie_list = sorted(list(enumerate(distances)), key=lambda x: x[1], reverse=True)[1:5+1]

    names, ids = [], []
    for i in movie_list:
        names.append(movies.iloc[i[0]].title)
        ids.append(int(movies.iloc[i[0]].movie_id))

    return names, ids


# ---------------------- UI START ------------------------------
selected_movie = st.selectbox("🎥 Select a Movie", movies['title'].values)

if st.button("🚀 Show Recommendations"):
    names, ids = recommend(selected_movie)

    cols = st.columns(5)

    for i in range(5):
        movie_id = ids[i]
        poster, overview, trailer = fetch_movie_details(movie_id)
        cast_list = fetch_cast(movie_id)

        with cols[i]:
            st.markdown("<div class='movie-card'>", unsafe_allow_html=True)

            st.image(poster, width=220)

            # Title
            st.markdown(f"<div class='movie-title'>{names[i]}</div>", unsafe_allow_html=True)

            # -------- Scrollable Overview ----------
            with st.expander("📘 Overview"):
                st.markdown(
                    f"""
                    <div style="
                        max-height:150px;
                        overflow-y:auto;
                        text-align:justify;
                        padding-right:10px;
                        color:white;">
                        {overview}
                    </div>
                    """,
                    unsafe_allow_html=True
                )

            # -------- Scrollable Cast ----------
            with st.expander("🎭 Cast"):
                st.markdown("<div style='max-height:160px; overflow-y:auto; padding-right:10px;'>", unsafe_allow_html=True)
                for actor, img in cast_list:
                    st.image(img, width=60)
                    st.markdown(f"<div class='cast-box'>{actor}</div>", unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

            # Trailer button
            if trailer:
                st.markdown(
                    f"""
                    <a href="{trailer}" target="_blank" style="
                        display:inline-block;
                        margin-top:10px;
                        padding:8px 14px;
                        background:linear-gradient(90deg,#ff0040,#ff7300);
                        color:white;
                        border-radius:6px;
                        text-decoration:none;
                        font-size:14px;
                        font-weight:bold;">
                        🎞 Watch Trailer
                    </a>
                    """,
                    unsafe_allow_html=True,
                )

            st.markdown("</div>", unsafe_allow_html=True)
