"""Download the official pinned SemStamp encoder and English Punkt tables."""
from .semstamp import ASSET_DIR, load_encoder


def main():
    import nltk
    target = ASSET_DIR / "nltk_data"
    target.mkdir(parents=True, exist_ok=True)
    if not nltk.download("punkt_tab", download_dir=str(target), quiet=False):
        raise RuntimeError("Could not download Punkt sentence tables.")
    encoder = load_encoder(local_files_only=False)
    print(f"SemStamp assets ready: {encoder.get_sentence_embedding_dimension()}-dimensional encoder")


if __name__ == "__main__":
    main()
