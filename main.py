from backend import (
    transcribe_audio,
    extractive_tfidf_summary,
    abstractive_bart_summary,
    hybrid_summary
)

if __name__ == "__main__":
    transcript = transcribe_audio("audio.webm")

    print("\nChoose summary type:")
    print("1. Extractive")
    print("2. Abstractive")
    print("3. Hybrid")

    choice = input("Enter 1 / 2 / 3: ")

    if choice == "1":
        summary = extractive_tfidf_summary(transcript)
    elif choice == "2":
        summary = abstractive_summary(transcript)
    elif choice == "3":
        summary = hybrid_summary(transcript)
    else:
        print("Invalid choice")
        exit()

    print("\n--- SUMMARY ---\n")
    print(summary)
