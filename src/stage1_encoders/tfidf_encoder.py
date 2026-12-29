from pathlib import Path
import pandas as pd
from scipy.sparse import csr_matrix, hstack, save_npz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.stage0_data.attr_extractor import normalize_search_text


def encode_tfidf(
    titles: pd.Series | list[str],
    word_max_features: int = 35000,
    char_max_features: int = 35000,
    output_path: str | Path | None = None,
    return_components: bool = False,
) -> csr_matrix | tuple[csr_matrix, csr_matrix, csr_matrix]:
    """Build L2-normalized Word + Char-wb TF-IDF sparse representations."""
    texts = [normalize_search_text(t).lower().strip() for t in titles]
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        max_features=word_max_features,
        sublinear_tf=True,
    )
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        max_features=char_max_features,
        sublinear_tf=True,
    )

    x_word = normalize(word_vec.fit_transform(texts), norm="l2", axis=1).astype("float32")
    x_char = normalize(char_vec.fit_transform(texts), norm="l2", axis=1).astype("float32")
    x_tfidf = normalize(hstack([x_word, x_char], format="csr"), norm="l2", axis=1).astype("float32")

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        save_npz(output_path, x_tfidf)
    if return_components:
        return x_tfidf, x_word, x_char
    return x_tfidf
