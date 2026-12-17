# Search Engine

A small Python script that mimics a search engine: give it a query and a folder of text documents, and it tells you which document matches the query best.

It does this with tf-idf weights and cosine similarity. The documents in this repo are 30 US presidential debate transcripts from 1960 to 2012, one file per debate, named by date.

## Example

```
$ python3 search_engine.py 'terror attack' ./presidential_debates/
(2004-09-30.txt, 0.026893338131)
```

The output is the best matching document and its cosine similarity score.

Add `--top N` to see more than one result:

```
$ python3 search_engine.py 'nuclear weapons soviet union' ./presidential_debates/ --top 3
(1984-10-21.txt, 0.020162196195)
(1960-10-21.txt, 0.020123935686)
(1960-10-13.txt, 0.019729453775)

$ python3 search_engine.py 'health insurance wall street' ./presidential_debates/ --top 5
(2012-10-03.txt, 0.033877975254)
(2008-10-07.txt, 0.028043548302)
(2008-10-15.txt, 0.024146396755)
(2008-09-26.txt, 0.023057677593)
(2012-10-16.txt, 0.022236096452)
```

If none of the query words appear in any document you get `None`:

```
$ python3 search_engine.py 'vector entropy' ./presidential_debates/
(None, 0.000000000000)
```

A word that appears in every document also gives `None`, because it says nothing about which document is the better match:

```
$ python3 search_engine.py 'president' ./presidential_debates/
(None, 0.000000000000)
```

All of the output above is copied from real runs.

## Setup

You need Python 3 and [nltk](https://www.nltk.org/install.html).

```
git clone https://github.com/nishad10/searchEngine.git
cd searchEngine
pip install -r requirements.txt
python3 -m nltk.downloader stopwords
```

The last line downloads the list of English stopwords that nltk needs. You only do it once.

## Usage

```
python3 search_engine.py [--top N] query directory
```

- `query` is the search query, in quotes.
- `directory` is the folder with your documents. Every `.txt` file in it is read.
- `--top N` prints the N best matches. Without it you get only the best one.

It works on any folder of `.txt` files, not only the debates.

## How it works

1. **Clean up the text.** Each document is lowercased and split into words (letters only). Common words like "the" and "and" (stopwords) are dropped, and the rest are stemmed with the Porter stemmer so "attack", "attacks" and "attacked" count as the same word.
2. **Weigh every word in every document.** The weight is tf-idf:
   - tf (term frequency) is `1 + log10(times the word appears in the document)`.
   - idf (inverse document frequency) is `log10(number of documents / number of documents with the word)`. A rare word gets a high idf. A word in every document gets 0.
   - The weight is tf × idf, and each document's weights are then normalized so long documents do not win just by being long.
3. **Weigh the query.** The query goes through the same clean up. Its words get the tf weight only, normalized the same way.
4. **Score.** For each document, multiply the query weight and the document weight of every query word and add them up. This is the cosine similarity. The document with the highest score wins.

The index is built in memory each time the script runs, which takes a few seconds for the 30 debates.

## Changes in the 2026 cleanup

The first version was written in 2020. It was fixed up later:

- A query with one word in the documents and one word not in them (like `terror entropy`) crashed. It now ignores the unknown word.
- The old version only looked at the 10 best documents for each query word and estimated the rest. When the estimate was not good enough it printed `fetch more` and gave no answer. It now scores every document exactly, so there is always an answer and `fetch more` is gone.
- It used to only consider documents that matched the first word of the query.
- Running it without the nltk stopwords, or without arguments, now prints what to do.
- Added `--top N`, `requirements.txt` and `.gitignore`. Only `.txt` files are read, in name order, so results are the same on every machine.
