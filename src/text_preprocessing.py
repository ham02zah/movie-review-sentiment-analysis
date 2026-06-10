import re
import html
from bs4 import BeautifulSoup


def clean_text(text):
    """
    Clean movie review text before model training or prediction.

    Steps:
    1. Convert HTML entities.
    2. Remove HTML tags.
    3. Convert text to lowercase.
    4. Remove URLs.
    5. Remove non-letter characters.
    6. Remove extra spaces.
    """

    text = str(text)

    text = html.unescape(text)

    text = BeautifulSoup(text, "html.parser").get_text(separator=" ")

    text = text.lower()

    text = re.sub(r"http\S+|www\S+", " ", text)

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text