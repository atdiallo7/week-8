import re

import requests
import streamlit as st

from apputil import *

QUOTES_URL = ("https://raw.githubusercontent.com/leontoddjohnson/datasets/"
              "main/text/inspiration_quotes.txt")


@st.cache_data
def load_corpus():
    '''Download the inspirational quotes and join them into one corpus.'''
    quotes_raw = requests.get(QUOTES_URL, timeout=30).text

    # Each quote sits between unique quote characters, so keep every other
    # piece after splitting on them
    quotes = quotes_raw.replace('\n', ' ')
    quotes = re.split("[“”]", quotes)[1::2]

    corpus = ' '.join(quotes)
    corpus = re.sub(r"\s+", " ", corpus)
    return corpus.strip()


@st.cache_resource
def get_generator(corpus, k=1):
    text_gen = MarkovText(corpus, k=k)
    text_gen.get_term_dict()
    return text_gen


st.write(
'''
# Week 8: Markov Chain Text Generation

Generate "inspirational quotes" with a Markov chain: each next word is picked
at random from the words that followed the last `k` words in the
[quotes dataset](https://raw.githubusercontent.com/leontoddjohnson/datasets/main/text/inspiration_quotes.txt).
''')

corpus = load_corpus()

k = st.radio("State window size (k words)", [1, 2, 3], horizontal=True)
text_gen = get_generator(corpus, k)

st.caption(f"{len(corpus.split()):,} words in the corpus, "
           f"{len(text_gen.term_dict):,} unique states.")

seed_term = st.text_input(f"Seed term, up to {k} word(s) "
                          "(leave blank for a random start)",
                          value="").strip()
term_count = st.slider("Number of terms", min_value=2, max_value=100,
                       value=15)

if st.button("Generate", type="primary"):
    try:
        text = text_gen.generate(seed_term=seed_term or None,
                                 term_count=term_count)
        st.write(f"> {text}")
    except ValueError as error:
        st.error(error)

with st.expander("Compare k = 1, 2 and 3"):
    st.write("Larger windows copy longer stretches of real quotes, so the "
             "text reads more coherently, but it is also less original. "
             "With a corpus this small, k = 3 mostly repeats quotes word for "
             "word.")
    if st.button("Generate one of each"):
        for window in [1, 2, 3]:
            sample = get_generator(corpus, window).generate(
                term_count=term_count)
            st.write(f"**k = {window}:** {sample}")

with st.expander("Look up a state's transitions"):
    term = st.text_input(f"State ({k} word(s))", value="comes").strip()
    if term:
        words = term.split()
        key = words[0] if k == 1 else tuple(words)
        followers = text_gen.term_dict.get(key)
        if followers is None:
            st.write(f"*{term}* is not in the corpus.")
        elif not followers:
            st.write(f"*{term}* is never followed by another word.")
        else:
            st.write(f"*{term}* is followed by {len(followers)} words "
                     f"({len(set(followers))} unique):")
            st.write(", ".join(followers))
