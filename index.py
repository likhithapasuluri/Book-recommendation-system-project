import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

# --- Sample Data (Expanded to 10 books) ---
sample_data = {
    'title': [
        "The Lord of the Rings: The Fellowship of the Ring",
        "Dune",
        "The Hitchhiker's Guide to the Galaxy",
        "The Name of the Wind",
        "The Chronicles of Narnia: The Lion, the Witch and the Wardrobe",
        "The Martian",
        "Mistborn: The Final Empire",
        "A Game of Thrones",
        "The Blade Itself",
        "The Golden Compass",
        "Harry Potter and the Sorcerer's Stone",
        "The Hobbit",
        "Twilight",
        "The Great Gatsby",
        "Pride and Prejudice",
        "To Kill a Mockingbird",
        "The Catcher in the Rye",
        "The Da Vinci Code",
        "The Hunger Games",
        "1984",
        "To the Lighthouse"
    ],
    'author': [
        "J.R.R. Tolkien",
        "Frank Herbert",
        "Douglas Adams",
        "Patrick Rothfuss",
        "C.S. Lewis",
        "Andy Weir",
        "Brandon Sanderson",
        "George R.R. Martin",
        "Joe Abercrombie",
        "Philip Pullman",
         "J.K. Rowling",
        "J.R.R. Tolkien",
        "Stephenie Meyer",
        "F. Scott Fitzgerald",
        "Jane Austen",
        "Harper Lee",
        "J.D. Salinger",
        "Dan Brown",
        "Suzanne Collins",
        "George Orwell",
        "Virginia Woolf"
    ],
    'description': [
        "A hobbit named Frodo Baggins inherits a powerful magical ring and must destroy it in a perilous quest.",
        "On a desert planet, a nobleman's son takes control of his family's stewardship and battles for survival.",
        "An English man survives the destruction of Earth by an alien race and travels through space with an alien friend.",
        "A young man with a mysterious past seeks to understand the truth about a legendary hero and magic.",
        "Four siblings discover a magical wardrobe that leads to the fantasy world of Narnia, where they must defeat a witch.",
        "An astronaut is left behind on Mars and must use his scientific knowledge to survive.",
        "A world where magic is harnessed by ingesting metals, a young girl discovers her unique abilities and plans a heist.",
        "In a medieval fantasy world, noble houses are locked in a brutal power struggle for the Iron Throne.",
        "A barbarian, a crippled torturer, and an arrogant nobleman are thrown together in a bloody conflict in a grim world.",
        "A young girl travels to the frozen north to rescue her friend from a sinister organization and uncover the truth about a magical substance.",
        "A young boy discovers he is a wizard and attends a magical school.",
        "A hobbit goes on a quest to reclaim a lost dwarf kingdom.",
        "A teenage girl falls in love with a vampire.",
        "A mysterious millionaire throws lavish parties in 1920s New York.",
        "A spirited young woman navigates issues of manners and marriage in 19th-century England.",
        "A lawyer defends a black man accused of raping a white girl in the Deep South.",
        "A teenager tells the story of his life after being expelled from prep school.",
        "A symbologist uncovers a secret society while investigating a murder in Paris.",
        "A girl volunteers as tribute in a televised fight to the death.",
        "A dystopian novel about a totalitarian regime and surveillance.",
        "A stream-of-consciousness novel exploring the inner thoughts of its characters."
    ],
    'image_url': [
        "https://m.media-amazon.com/images/I/71lKy8RoFUL._SY466_.jpg",
        "https://encrypted-tbn0.gstatic.com/images?q=tbn:ANd9GcTF0q3v6SOSd7SxngBww5RYgTAWTrxuz02j2sAw1YOESVMS__uzzD11fQXPMSsDUwDk6d8&usqp=CAU",
        "https://m.media-amazon.com/images/I/51E7YdMbUML._SY445_SX342_ControlCacheEqualizer_.jpg",
        "https://m.media-amazon.com/images/I/51robSuEIcL._SY445_SX342_ControlCacheEqualizer_.jpg",
        "https://m.media-amazon.com/images/I/81N3dK1fIIL.SY425.jpg",
        "https://m.media-amazon.com/images/I/31tmbHxILnL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/819QiGHVtbL.SY425.jpg",
        "https://m.media-amazon.com/images/I/71P+4DslKmL.jpg",
        "https://m.media-amazon.com/images/I/51s-weWqwQL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/41CZj7t2PVL.SY445_SX342_ControlCacheEqualizer.jpg",
         "https://m.media-amazon.com/images/I/51dOacmuzvL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/814k9atbkQL.SY466.jpg",
        "https://m.media-amazon.com/images/I/31RWy1okQlL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/71f6MA9NNJL.SY425.jpg",
        "https://m.media-amazon.com/images/I/41TQmfiLWAL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/51Z9p5AecCL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/418bOQWiRBL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/4182WHOHqUL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/41I0GHe7MdL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/513pvzyerWL.SY445_SX342_ControlCacheEqualizer.jpg",
        "https://m.media-amazon.com/images/I/412yt8vrtuL.SY445_SX342_ControlCacheEqualizer.jpg"
    ]
}
df = pd.DataFrame(sample_data)

# --- Feature Extraction ---
# TfidfVectorizer converts text data into a matrix of TF-IDF features.
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['description'])

# linear_kernel calculates the cosine similarity between each document.
cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

# --- Helper Function to Get Recommendations ---
def get_recommendations(title, df, cosine_sim):
    """
    Generates a list of book recommendations based on cosine similarity.
    """
    indices = pd.Series(df.index, index=df['title']).drop_duplicates()
    idx = indices.get(title)
    if idx is None:
        return pd.DataFrame()
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:6]  # Get the top 5, skipping the first (itself)
    book_indices = [i[0] for i in sim_scores]
    return df.iloc[book_indices][['title', 'author', 'description', 'image_url']]

# --- Streamlit App ---
st.title("📚 Book Recommendation System")
st.write("Find books with similar plots or themes based on your selection.")

selected_book = st.selectbox(
    "Choose a book:",
    df['title'].tolist()
)

if st.button("Get Recommendations"):
    with st.spinner("Finding recommendations..."):
        recommendations = get_recommendations(selected_book, df, cosine_sim)

    if recommendations.empty:
        st.error("Sorry, no recommendations found for this book.")
    else:
        st.subheader("Top Recommendation:")
        # Display the top recommendation prominently
        top_rec = recommendations.iloc[0]
        col1, col2 = st.columns([1, 2])
        with col1:
            st.image(top_rec['image_url'], use_container_width=True)
        with col2:
            st.markdown(f"{top_rec['title']}")
            st.markdown(f"By {top_rec['author']}")
            st.write(top_rec['description'])

        if len(recommendations) > 1:
            st.subheader("Other Recommendations:")
            other_recs = recommendations.iloc[1:]
            cols = st.columns(len(other_recs))
            for idx, row in other_recs.iterrows():
                with cols[other_recs.index.get_loc(idx)]:
                    st.image(row['image_url'], use_container_width=True)
                    st.markdown(f"{row['title']}")
                    st.markdown(f"By {row['author']}")
                    st.write(f"{row['description'][:80]}...")
