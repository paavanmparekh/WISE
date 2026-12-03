"""Download English lexical data used by the synonym robustness attack."""
from .synonyms import ASSET_DIR


def main():
    import nltk
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    for name in ('wordnet', 'averaged_perceptron_tagger_eng'):
        if not nltk.download(name, download_dir=str(ASSET_DIR), raise_on_error=True):
            raise RuntimeError(f'Could not download {name}.')
    print('Synonym attack resources ready.')


if __name__ == '__main__':
    main()
