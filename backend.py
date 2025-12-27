import os
import re
import uuid
import numpy as np
import yt_dlp
import whisper

from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import pipeline
os.environ["PATH"] += os.pathsep + r"C:\ffmpeg\bin"

def download_audio(youtube_url):
    output_dir = "audio"
    os.makedirs(output_dir, exist_ok=True)

    file_id = str(uuid.uuid4())
    output_path = os.path.join(output_dir, f"{file_id}.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_path,
        "quiet": True,
        "noplaylist": True,
        "js_runtimes": {   # ✅ MUST be a dict
            "deno": {}
        },
        "postprocessors": [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([youtube_url])

    return os.path.join(output_dir, f"{file_id}.mp3")
def chunk_text(text, max_words=350):
    words = text.split()
    for i in range(0, len(words), max_words):
        yield " ".join(words[i:i + max_words])
def transcribe_audio(filename):
    model = whisper.load_model("base")
    result = model.transcribe(filename)
    return result["text"]
def split_sentences(text, chunk_size=18):
    """
    Split text into pseudo-sentences using word chunks.
    Works even when punctuation is missing.
    """
    words = text.split()
    sentences = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i+chunk_size])
        if len(chunk.strip()) > 30:
            sentences.append(chunk)

    return sentences


def extractive_tfidf_summary(text, num_sentences=3):
    sentences = split_sentences(text)

    if len(sentences) <= num_sentences:
        return text

    vectorizer = TfidfVectorizer(stop_words="english")
    tfidf_matrix = vectorizer.fit_transform(sentences)

    sentence_scores = tfidf_matrix.sum(axis=1).A1
    top_indices = np.argsort(sentence_scores)[-num_sentences:]
    top_indices = sorted(top_indices)

    selected = []
    for i in top_indices:
        if not any(sentences[i] in s for s in selected):
            selected.append(sentences[i])

    return " ".join(selected)

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn",
    device=-1
)

def abstractive_bart_summary(text, max_length=120, min_length=40):
    chunks = list(chunk_text(text))

    summaries = []
    for chunk in chunks:
        result = summarizer(
            chunk,
            max_length=max_length,
            min_length=min_length,
            do_sample=False
        )
        summaries.append(result[0]["summary_text"])

    return " ".join(summaries)
def hybrid_summary(text):
    extractive = extractive_tfidf_summary(text, num_sentences=5)
    # limit max_length to prevent CPU hang
    return abstractive_bart_summary(extractive, max_length=100, min_length=30)
