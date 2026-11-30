import streamlit as st
import pandas as pd
import re
import numpy as np
import time
import os
import html
from datetime import datetime
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

results_file = "data/study_results.csv"

supabase_results_table_name = "study_results"
follow_up_results_file = "data/study_follow_up.csv"
supabase_follow_up_table_name = "study_follow_up"

def supabase_credentials_are_configured():
    try:
        return "supabase" in st.secrets
    except Exception:
        return False

@st.cache_resource
def get_supabase_client():
    from supabase import create_client
    return create_client(st.secrets["supabase"]["url"], st.secrets["supabase"]["key"])

def save_study_response_row(study_response_row, supabase_table_name=supabase_results_table_name, local_csv_file=results_file):
    """Save one row. Returns True only if the row was stored."""
    if supabase_credentials_are_configured():
        try:
            get_supabase_client().table(supabase_table_name).insert(study_response_row, returning="minimal").execute()
            return True
        except Exception as supabase_save_error:
            st.error(
                "Your response could not be saved. Please tell the study researcher "
                f"before closing this page. ({supabase_save_error})"
            )
            return False

    response_dataframe = pd.DataFrame([study_response_row])
    results_file_has_content = os.path.exists(local_csv_file) and os.path.getsize(local_csv_file) > 0
    response_dataframe.to_csv(
        local_csv_file,
        mode = "a" if results_file_has_content else "w",
        header = not results_file_has_content,
        index = False,
    )
    return True

st.set_page_config(
    page_title = "Book Discovery Study",
    layout = "wide"
)

st.markdown(
    """
    <style>
        /* Center and constrain the content */
        .main .block-container {
            max-width: 1100px;
            padding-top: 3rem;
            padding-bottom: 3rem;
        }

         /* Primary buttons (View, Start Study, Submit choice) */
        .stButton button[kind="primary"],
        .stFormSubmitButton button {
            background-color: #315C45;
            border: none;
            border-radius: 8px;
            padding: 0.5rem 1.2rem;
        }

        .stButton button[kind="primary"] p,
        .stFormSubmitButton button p {
            color: #FFFEFA !important;
        }

        .stButton button[kind="primary"]:hover,
        .stFormSubmitButton button:hover {
            background-color: #244633;
        }

        /* Secondary buttons (Dismiss, Back) */
        .stButton button[kind="secondary"] {
            background-color: transparent;
            border: 1px solid #C9BFAE;
            border-radius: 8px;
            padding: 0.5rem 1.2rem;
        }

        .stButton button[kind="secondary"] p {
            color: #6B655A !important;
        }

        .stButton button[kind="secondary"]:hover {
            border-color: #8A8479;
        }

        /* Dividers */
        hr {
            border-color: #DED6C8;
        }

        /* Book card titles: fixed two-line slot so everything below aligns */
        .book-card-title {
            font-size: 1.35rem;
            font-weight: 700;
            line-height: 1.3;
            color: #302F29;
            height: calc(1.35rem * 1.3 * 2);
            display: -webkit-box;
            -webkit-line-clamp: 2;
            -webkit-box-orient: vertical;
            overflow: hidden;
            margin-bottom: 0.5rem;
        }
    </style>
    """,
    unsafe_allow_html = True,
)

# session state
if "dismissed" not in st.session_state:
    st.session_state.dismissed = set()

if "selected_book" not in st.session_state:
    st.session_state.selected_book = None

if "completed_conditions" not in st.session_state:
    st.session_state.completed_conditions = set()
    st.session_state.chosen_books_by_task = {}

if "study_stage" not in st.session_state:
    st.session_state.study_stage = "setup"

if "participant_id" not in st.session_state:
    st.session_state.participant_id = ""

if "books_viewed_count" not in st.session_state:
    st.session_state.books_viewed_count = 0

if "books_dismissed_count" not in st.session_state:
    st.session_state.books_dismissed_count = 0

english_author_names = {
    "Аркадий Стругацкий": "Arkady Strugatsky",
    "刘慈欣": "Liu Cixin",
    "Евгений Иванович Замятин": "Yevgeny Zamyatin",
    "村上春樹": "Haruki Murakami",
    "Михаил Афанасьевич Булгаков": "Mikhail Bulgakov",
    "Лев Толстой": "Leo Tolstoy",
    "小川洋子": "Yoko Ogawa",
    "Ὅμηρος": "Homer",
    "Όμηρος": "Homer",
    "老子": "Laozi",
    "Антон Павлович Чехов": "Anton Chekhov",
    "孙武 (Sun Tzu)": "Sun Tzu",
     "Fiódor Dostoievski": "Fyodor Dostoevsky"
}

english_book_titles = {
    "三体": "The Three-Body Problem",
    "Мы": "We",
    "羊をめぐる冒険": "A Wild Sheep Chase",
    "Das Parfum": "Perfume: The Story of a Murderer",
    "Мастер и Маргарита": "The Master and Margarita",
    "走ることについて語るときに僕の語ること": "What I Talk About When I Talk About Running",
    "Анна Каренина": "Anna Karenina",
    "ねじまき鳥クロニクル": "The Wind-Up Bird Chronicle",
    "色彩を持たない多崎つくると、彼の巡礼の年": "Colorless Tsukuru Tazaki and His Years of Pilgrimage",
    "密やかな結晶": "The Memory Police",
    "Ὀδύσσεια": "The Odyssey",
    "Odyssey": "The Odyssey",
    "Ἰλιάς": "The Iliad",
    "Смерть Ивана Ильича": "The Death of Ivan Ilyich",
    "कामसूत्र": "Kama Sutra",
     "Преступление и наказание": "Crime and Punishment",
    "Записки изъ подполья": "Notes from Underground",
    "На Дрини ћуприја (Na Drini ćuprija)": "The Bridge on the Drina",
    "変な絵": "Strange Pictures",
    "채식주의자": "The Vegetarian",
    "Братья Карамазовы": "The Brothers Karamazov",
    "소년이 온다": "Human Acts",
    "Κρίτων": "Crito"
}

# load catalog
@st.cache_data
def load_catalog():
    catalog = pd.read_pickle("data/study_catalog_with_embeddings.pkl")
    catalog.columns = catalog.columns.str.lower()

    books_with_non_english_descriptions = [
        "変な絵",
        "密やかな結晶",
        "Ramayana, a Holy Bible of India",
        "Romance of the three kingdoms",
    ]
    catalog = catalog[~catalog["title"].isin(books_with_non_english_descriptions)]
    catalog = catalog.dropna(subset=["embedding", "title"])
    catalog = catalog[
        ~catalog["title"].str.contains(
            r"^Novels\s*\(|^Complete Novels and Stories$",
            case=False,
            na=False,
        )
    ].copy()

    catalog["ratings_average"] = pd.to_numeric(catalog["ratings_average"], errors="coerce")
    catalog["ratings_count"] = pd.to_numeric(catalog["ratings_count"], errors="coerce").fillna(0)

    median_rating = catalog["ratings_average"].median()

    # Bayesian average: every book is treated as if it also had this many
    # ratings at the median, so books with few ratings can't top the list.
    prior_ratings_count = 50

    catalog["ratings_average"] = catalog["ratings_average"].fillna(median_rating)

    catalog["bayesian_rating"] = (
        (catalog["ratings_count"] * catalog["ratings_average"] + prior_ratings_count * median_rating)
        / (catalog["ratings_count"] + prior_ratings_count)
    )

    catalog["author"] = catalog["author"].replace(english_author_names)
    catalog["title"] = catalog["title"].replace(english_book_titles)
    catalog = catalog.drop_duplicates(subset=["title"])

    return catalog

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def rank_by_preference(candidate_books, reading_preference_text):
    if not reading_preference_text.strip():
        return candidate_books

    embedding_model = load_embedding_model()
    preference_embedding = embedding_model.encode([reading_preference_text])

    book_embeddings = np.array(candidate_books["embedding"].tolist())
    similarity_scores = cosine_similarity(
        preference_embedding,
        book_embeddings,
    ).flatten()

    ranked_books = candidate_books.copy()
    ranked_books["preference_score"] = similarity_scores

    return ranked_books.sort_values(
        "preference_score",
        ascending = False
    )

# page title
st.markdown(
    """
    <div style="text-align: center;">
        <h1>📚 Book Discovery Study</h1>
        <p style="font-size: 1.1rem;">
            Help me understand how people discover their next book.
        </p>
    </div>
    """,
    unsafe_allow_html = True,
)
st.divider()

if st.session_state.study_stage == "setup":
    st.subheader("Welcome!")

    st.write(
        "Thank you for participating in this book discovery study. "
        "You will explore two different book discovery interfaces "
        "and answer a few questions about your experience."
    )

    participant_id_input = st.text_input("Participant ID", placeholder="e.g., P01")

    if st.button("Start Study", type="primary"):
        if not re.fullmatch(r"P\d{2}", participant_id_input.strip(), re.IGNORECASE):
            st.error("Please enter a valid participant ID (e.g., P01).")
        else:
            participant_id = participant_id_input.strip().upper()
            participant_number = int(participant_id[1:])

            if participant_number % 2 == 1:
                st.session_state.study_order = ["Traditional Search", "Guided Discovery"]
            else:
                st.session_state.study_order = ["Guided Discovery", "Traditional Search"]

            st.session_state.dismissed = set()
            st.session_state.selected_book = None
            st.session_state.books_viewed_count = 0
            st.session_state.books_dismissed_count = 0
            st.session_state.completed_conditions = set()
            st.session_state.study_started_at = None
            st.session_state.pop("scroll_to_top", None)

            st.session_state.participant_id = participant_id
            st.session_state.study_stage = "first_task"
            st.rerun()

    st.stop()

if st.session_state.study_stage == "follow_up":
    st.subheader("A few final questions")
    first_interface_name, second_interface_name = st.session_state.study_order
    chosen_books_by_task = st.session_state.chosen_books_by_task

    with st.form("follow_up_questions"):
        preferred_interface_answer = st.radio(
            "Which interface would you rather use to find your next book?",
            ["The first interface", "The second interface", "No preference"],
            index=None,
        )
        preference_reason = st.text_area("Why?")
        frustration_text = st.text_area(
            "What, if anything, was frustrating or confusing in either interface?"
        )
        heard_of_task_1_book = st.radio(
            f'Had you heard of "{chosen_books_by_task.get(1, "your first pick")}" (your pick in task 1) before today?',
            ["Yes", "No"],
            index=None,
        )
        heard_of_task_2_book = st.radio(
            f'Had you heard of "{chosen_books_by_task.get(2, "your second pick")}" (your pick in task 2) before today?',
            ["Yes", "No"],
            index=None,
        )
        reading_frequency = st.radio(
            "How often do you read for fun?",
            ["Weekly or more", "Monthly", "A few times a year", "Rarely"],
            index=None,
        )
        book_discovery_sources = st.multiselect(
            "How do you usually find books to read? (Select all that apply)",
            ["Friends or family", "Social media / BookTok", "Goodreads",
             "Browsing a bookstore or library", "Lists or reviews", "Other"],
        )
        follow_up_submitted = st.form_submit_button("Finish study")

    if follow_up_submitted:
        required_multiple_choice_answers = [
            preferred_interface_answer, heard_of_task_1_book, heard_of_task_2_book, reading_frequency
        ]
        if any(answer is None for answer in required_multiple_choice_answers):
            st.error("Please answer every multiple-choice question before finishing.")
        else:
            interface_name_by_answer = {
                "The first interface": first_interface_name,
                "The second interface": second_interface_name,
            }
            follow_up_row = {
                "participant_id": st.session_state.participant_id,
                "interface_order": f"{first_interface_name} then {second_interface_name}",
                "preferred_interface": interface_name_by_answer.get(preferred_interface_answer, "No preference"),
                "preference_reason": preference_reason.strip(),
                "frustrations": frustration_text.strip(),
                "task_1_book": chosen_books_by_task.get(1),
                "heard_of_task_1_book": heard_of_task_1_book,
                "task_2_book": chosen_books_by_task.get(2),
                "heard_of_task_2_book": heard_of_task_2_book,
                "reading_frequency": reading_frequency,
                "book_discovery_sources": "; ".join(book_discovery_sources),
                "submitted_at": datetime.now().isoformat(timespec="seconds"),
            }
            follow_up_was_saved = save_study_response_row(
                follow_up_row, supabase_follow_up_table_name, follow_up_results_file
            )
            if follow_up_was_saved:
                st.session_state.study_stage = "complete"
                st.rerun()

    st.stop()

if st.session_state.study_stage == "complete":
    st.subheader("Thank You for Participating!")

    st.write(
        "You have completed both book discovery tasks. "
        "Thank you for taking the time to participate in this study."
    )

    st.success("Your responses have been saved.")

    st.stop()

if st.session_state.study_stage == "first_task":
    current_condition = st.session_state.study_order[0]
else:
    current_condition = st.session_state.study_order[1]

# start timer when interface changes
if st.session_state.study_started_at is None:
    st.session_state.study_started_at = time.time()

task_number = 1 if st.session_state.study_stage == "first_task" else 2
st.markdown(f"**Task {task_number} of 2**")

st.info(
    "Your task: Find a book you would consider reading next. "
    "Explore the available books and open a book's details when you want to learn more."
)

# load shared catalog
full_catalog = load_catalog()

# filter out dismissed books
books_to_show = full_catalog[~full_catalog["title"].isin(st.session_state.dismissed)]

# interface controls (genres come from the full catalog so dismissing can't remove one)
genre_options = sorted(full_catalog["subject"].dropna().unique().tolist())

if current_condition == "Traditional Search":
    title_search_query = st.text_input("Search books by title")
    selected_genre = st.selectbox(
        "Filter by genre",
        ["All genres"] + genre_options,
    )
else:
    st.subheader("Let's find a book for you")
    st.write("Choose a genre and tell us what kind of story you're in the mood for.")

    selected_genre = st.selectbox(
        "What genre interests you?",
        ["All genres"] + genre_options,
    )
    
    reading_preference_text = st.text_input(
        "What would you like in a book?",
        placeholder="e.g., a clever mystery with an unexpected ending",
    )

    publication_period = st.selectbox(
        "When would you like the book to have been published?",
        [
            "Any year",
            "2000 or later",
            "1980–1999",
            "Before 1980",
        ],
    )

if selected_genre != "All genres":
    books_to_show = books_to_show[books_to_show["subject"] == selected_genre]
if current_condition == "Guided Discovery":
    if publication_period == "2000 or later":
        books_to_show = books_to_show[
            books_to_show["first_publish_year"] >= 2000
        ]

    elif publication_period == "1980–1999":
        books_to_show = books_to_show[
            books_to_show["first_publish_year"].between(1980, 1999)
        ]

    elif publication_period == "Before 1980":
        books_to_show = books_to_show[
            books_to_show["first_publish_year"] < 1980
        ]

# apply title search or guided ranking
if current_condition == "Traditional Search" and title_search_query:
    books_to_show = books_to_show[
        books_to_show["title"].str.contains(title_search_query, case = False, na = False, regex = False)
    ]

elif current_condition == "Guided Discovery" and reading_preference_text.strip():
    books_to_show = rank_by_preference(books_to_show, reading_preference_text)

# detail view
if st.session_state.selected_book:
    selected_book = st.session_state.selected_book
    st.divider()

    if st.button("← Back"):
        st.session_state.selected_book = None
        st.rerun()

    selected_book_author = selected_book["author"] if pd.notna(selected_book.get("author")) else "Author unavailable"
    st.title(selected_book["title"])
    st.caption(selected_book_author)
    st.metric("Rating", f"{selected_book.get('bayesian_rating', 0):.2f}")

    st.divider()
    st.subheader("Description")
    selected_book_description = selected_book.get("description", "")
    st.write(selected_book_description if pd.notna(selected_book_description) else "No description available")
    st.divider()

    if st.button("✕ Dismiss"):
        st.session_state.books_dismissed_count += 1
        st.session_state.dismissed.add(selected_book["title"])
        st.session_state.selected_book = None
        st.rerun()

    st.stop()

# pages
books_per_page = 10
total_pages = max(1, (len(books_to_show) + books_per_page - 1) // books_per_page)

page_number_widget_key = f"page_number_{st.session_state.study_stage}"
saved_page_number_key = f"saved_page_number_{st.session_state.study_stage}"

if saved_page_number_key not in st.session_state:
    st.session_state[saved_page_number_key] = 1

def remember_current_page_number():
    st.session_state[saved_page_number_key] = st.session_state[page_number_widget_key]

current_page_number = st.number_input(
    "Page", 1, total_pages,
    value = min(st.session_state[saved_page_number_key], total_pages),
    key = page_number_widget_key,
    on_change = remember_current_page_number
)
page_start_index = (current_page_number - 1) * books_per_page
page_end_index = page_start_index + books_per_page
books_on_current_page = books_to_show.iloc[page_start_index:page_end_index]

# empty state
if books_on_current_page.empty:
    st.info("No books to show")
    st.stop()

# grid view
st.subheader("Recommendations")

CARD_HEIGHT_PX = 250
BOOKS_PER_ROW = 2

for row_start_index in range(0, len(books_on_current_page), BOOKS_PER_ROW):
    books_in_this_row = books_on_current_page.iloc[row_start_index:row_start_index + BOOKS_PER_ROW]
    row_columns = st.columns(BOOKS_PER_ROW)

    for column, (_, book_row) in zip(row_columns, books_in_this_row.iterrows()):
        with column:
            with st.container(border=True, height=CARD_HEIGHT_PX):
                escaped_book_title = html.escape(book_row["title"])
                st.markdown(
                    f'<div class="book-card-title" title = "{escaped_book_title}">{escaped_book_title}</div>',
                    unsafe_allow_html = True,
                )

                author = book_row["author"] if pd.notna(book_row.get("author")) else "Author unavailable" 
                st.caption(author)

                st.write(f"⭐ {book_row.get('bayesian_rating', 0):.2f} / 5")

                view_button_column, dismiss_button_column = st.columns(2)

                with view_button_column:
                    if st.button("View", key=f"view_{book_row['title']}", type="primary", use_container_width=True):
                        st.session_state.books_viewed_count += 1
                        st.session_state.selected_book = book_row.to_dict()
                        st.rerun()

                with dismiss_button_column:
                    if st.button("Dismiss", key=f"del_{book_row['title']}", use_container_width=True):
                        st.session_state.books_dismissed_count += 1
                        st.session_state.dismissed.add(book_row["title"])
                        st.rerun()

st.divider()
st.subheader("Record your choice")
book_titles = books_to_show["title"].tolist()

if book_titles:
    with st.form("study_response"):
        chosen_book = st.selectbox(
            "Which book would you choose?",
            book_titles,
            key = f"chosen_book_selectbox_task_{task_number}"
        )

        confidence = st.slider(
            "How confident are you that this book matches what you wanted?",
            min_value = 1,
            max_value = 7,
            value = 4,
            key = f"confidence_slider_task_{task_number}"
        )

        ease = st.slider(
            "How easy was it to find a suitable book?",
            min_value = 1,
            max_value = 7,
            value = 4,
            key = f"ease_slider_task_{task_number}"
        )

        submitted = st.form_submit_button("Submit choice")


        if submitted:
            elapsed_seconds = round(
                time.time() - st.session_state.study_started_at, 2
            )
            response = {
                "participant_id": st.session_state.participant_id,
                "task_number": task_number,
                "current_condition": current_condition,
                "chosen_book": chosen_book,
                "confidence": confidence,
                "ease": ease,
                "time_seconds": elapsed_seconds,
                "books_viewed_count": st.session_state.books_viewed_count,
                "books_dismissed_count": st.session_state.books_dismissed_count,
                "submitted_at": datetime.now().isoformat(timespec = "seconds")
            }

            response_was_saved = save_study_response_row(response)
            if not response_was_saved:
                st.stop()

            st.session_state.completed_conditions.add(current_condition)
            st.session_state.chosen_books_by_task[task_number] = chosen_book
            st.session_state.study_started_at = None

            if len(st.session_state.completed_conditions) == 2:
                st.session_state.study_stage = "follow_up"
            else:
                st.session_state.study_stage = "second_task"
                st.session_state.books_viewed_count = 0
                st.session_state.books_dismissed_count = 0
                st.session_state.dismissed = set()
                st.session_state.selected_book = None
                st.session_state.scroll_to_top = True

            st.rerun()

if st.session_state.get("scroll_to_top", False):
    st.components.v1.html(
        """
        <script>
            const doc = window.parent.document;

            function scrollToPageTop() {
                const title = doc.querySelector("h1");
                let element = title;

                while (element && element !== doc.body) {
                    const style = window.parent.getComputedStyle(element);

                    if (
                        (style.overflowY === "auto" || style.overflowY === "scroll") &&
                        element.scrollHeight > element.clientHeight
                    ) {
                        element.scrollTo(0, 0);
                        break;
                    }

                    element = element.parentElement;
                }

                window.parent.scrollTo(0, 0);
                doc.documentElement.scrollTop = 0;
                doc.body.scrollTop = 0;
            }

            setTimeout(scrollToPageTop, 300);
            setTimeout(scrollToPageTop, 800);
        </script>
        """,
        height=0,
    )

    st.session_state.scroll_to_top = False