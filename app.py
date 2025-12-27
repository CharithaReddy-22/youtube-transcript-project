import streamlit as st
from backend import (
    download_audio,
    transcribe_audio,
    extractive_tfidf_summary,
    abstractive_bart_summary,
    hybrid_summary
)

# -------------------------------
# Session state
# -------------------------------
if "transcript" not in st.session_state:
    st.session_state.transcript = None

st.title("YouTube Transcript Summarizer 🎧📝")

# -------------------------------
# URL input
# -------------------------------
youtube_url = st.text_input("Enter YouTube URL")

# -------------------------------
# Process video
# -------------------------------
if st.button("Process Video"):
    if not youtube_url:
        st.warning("Please enter a YouTube URL")
    else:
        with st.spinner("Downloading audio..."):
            audio_path = download_audio(youtube_url)

        with st.spinner("Transcribing audio..."):
            st.session_state.transcript = transcribe_audio(audio_path)

        st.success("Transcript generated!")

# -------------------------------
# Show transcript
# -------------------------------
if st.session_state.transcript:
    st.subheader("Transcript")
    st.write(st.session_state.transcript)

    summary_type = st.radio(
        "Choose summary type",
        ["Extractive", "Abstractive", "Hybrid"]
    )

    if st.button("Generate Summary"):
        with st.spinner("Generating summary..."):
            if summary_type == "Extractive":
                summary = extractive_tfidf_summary(st.session_state.transcript)
            elif summary_type == "Abstractive":
                summary = abstractive_bart_summary(st.session_state.transcript)
            else:
                summary = hybrid_summary(st.session_state.transcript)

        st.subheader("Summary")
        st.write(summary)
