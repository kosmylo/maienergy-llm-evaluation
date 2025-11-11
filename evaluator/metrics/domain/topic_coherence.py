from __future__ import annotations
from typing import List, Optional

def topic_coherence_cv(
    texts: List[str],
    num_topics: int = 5,
    random_state: int = 0,
) -> Optional[float]:
    """
    Compute c_v topic coherence on model responses using a tiny LDA over
    tokenized sentences. Returns None if gensim/nltk are unavailable.
    """
    try:
        import nltk
        from nltk.corpus import stopwords
        from gensim.corpora import Dictionary
        from gensim.models import LdaModel
        from gensim.models.coherencemodel import CoherenceModel
    except Exception:
        return None

    # Tokenize & stopword filter
    try:
        nltk.data.find("tokenizers/punkt")
        nltk.data.find("corpora/stopwords")
    except LookupError:
        # If user didn't pre-download, fall back to whitespace tokenization
        stop_words = set()
        def tokenize(t: str): return [w for w in (t or "").lower().split() if w]
    else:
        stop_words = set(stopwords.words("english"))
        from nltk.tokenize import word_tokenize
        def tokenize(t: str):
            return [w.lower() for w in word_tokenize(t or "") if w.isalpha() and w.lower() not in stop_words]

    docs = [tokenize(t) for t in texts if (t or "").strip()]
    docs = [d for d in docs if len(d) >= 5]
    if len(docs) < 5:
        return None

    dictionary = Dictionary(docs)
    dictionary.filter_extremes(no_below=2, no_above=0.5, keep_n=5000)
    corpus = [dictionary.doc2bow(d) for d in docs]
    if len(dictionary) == 0:
        return None

    k = max(2, min(num_topics, max(2, len(docs) // 5)))
    lda = LdaModel(
        corpus=corpus,
        id2word=dictionary,
        num_topics=k,
        random_state=random_state,
        chunksize=256,
        passes=5,
        iterations=50,
        alpha="auto",
        eta="auto",
    )
    cm = CoherenceModel(model=lda, texts=docs, dictionary=dictionary, coherence="c_v")
    return float(cm.get_coherence())