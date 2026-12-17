#######################
# Name: Nishad Aherrao
# ID:   1001351291
#######################

import os
import sys
import math
import argparse
from collections import Counter
from nltk.stem.porter import PorterStemmer
from nltk.corpus import stopwords
from nltk.tokenize import RegexpTokenizer

# Empty Containers
wordListAll = []  # All tokens, one list per document
words = {}  # Dict of all tokens as key and value is the document frequency
filenames = []  # Filenames array
tf_idf = {}  # Final dict of tf_idf scores for given [document, token]  = score
idfList = {}  # Idf scores for tokens
postings = {}  # For every token, the documents it appears in {token: {docNumber: weight}}

tokenizer = RegexpTokenizer(r'[a-zA-Z]+')
stemmer = PorterStemmer()


def loadStopwords():  # Stopwords list, with a clear message if it was never downloaded
    try:
        return set(stopwords.words('english'))
    except LookupError:
        sys.exit("The NLTK stopwords list is missing. Run this once and try again:\n"
                 "    python3 -m nltk.downloader stopwords")


def tokenize(doc):  # Tokenize the document
    tokens = tokenizer.tokenize(doc)
    return tokens


def preprocessing(doc, stopwords):  # A function that does preprocessing on a document
    doc = doc.lower()
    tokens = tokenize(doc)
    tokensNoStopWords = removeStopwords(tokens, stopwords)
    tokenStem = [stemmer.stem(word) for word in tokensNoStopWords]
    return tokenStem


# Used in preprocessing, this removes stopwords given list of tokens
def removeStopwords(tokens, stopwords):
    sanitized = []
    for word in tokens:
        if word not in stopwords:
            sanitized.append(word)
    return sanitized


def unique(list1):  # gives us a unique list, keeping the order the tokens first appear in
    return list(dict.fromkeys(list1))


def document_frequency(word):  # gives the document frequency of a token
    return words.get(word, 0)


def getidf(token):  # gives idf values from dictionary, 0 if the token is in no document
    return idfList.get(token, 0)


# gives final normalized weights for a token given a filename
def getweight(filename, token):
    # get the doc number based on the file name
    doc = filenames.index(filename)
    return tf_idf.get((doc, token), 0)


def buildIndex(corpusroot, stopwordList):  # Read every document and calculate its tf-idf weights
    # Open the directory and read each .txt file one by one, in name order
    for filename in sorted(os.listdir(corpusroot)):
        path = os.path.join(corpusroot, filename)
        if not filename.endswith('.txt') or not os.path.isfile(path):
            continue
        with open(path, "r", encoding='UTF-8') as file:
            doc = file.read()
        filenames.append(filename)
        # Process data for one file
        wordListAll.append(preprocessing(doc, stopwordList))

    # words is a dict of all words in all documents and their values are the no of docs they appear in {health: 2}
    for docTokens in wordListAll:
        for token in set(docTokens):
            words[token] = words.get(token, 0) + 1

    # Calculate the tf-idf for all word tokens
    for i in range(len(wordListAll)):
        totaltfidf = 0
        counter = Counter(wordListAll[i])
        for token, tf in counter.items():
            tf = 1 + math.log(tf, 10)
            idf = math.log(len(wordListAll) / document_frequency(token), 10)
            idfList[token] = idf
            tf_idf[i, token] = tf * idf
            totaltfidf += (tf_idf[i, token] * tf_idf[i, token])  # magnitude
        # Normalize
        for token in counter:
            if totaltfidf > 0:
                tf_idf[i, token] = tf_idf[i, token] / math.sqrt(totaltfidf)
            postings.setdefault(token, {})[i] = tf_idf[i, token]


def rank(queryString, stopwordList):  # Every matching document and its similarity, best first
    # Get query tokens
    queryTokens = preprocessing(queryString, stopwordList)
    if not queryTokens:
        return []

    # For every unique token from query calculate its tf weight and normalize
    querytf = {}
    totalquerytf = 0  # Used for query tf normalizing (Magnitude)
    counter = Counter(queryTokens)
    for queryToken in unique(queryTokens):
        querytf[queryToken] = 1 + math.log(counter[queryToken], 10)
        totalquerytf += querytf[queryToken] * querytf[queryToken]
    for k, v in querytf.items():
        querytf[k] = v / math.sqrt(totalquerytf)

    # Summation of query weight * document weight, for every document
    # that has at least one of the query tokens
    docSimilarity = {}
    for queryToken, querytfweight in querytf.items():
        for doc, documentweight in postings.get(queryToken, {}).items():
            docSimilarity[doc] = docSimilarity.get(doc, 0) + querytfweight * documentweight

    # Highest score first, ties go to the earlier filename
    ranked = sorted(docSimilarity.items(), key=lambda kv: (-kv[1], filenames[kv[0]]))
    return [(filenames[doc], score) for doc, score in ranked if score > 0]


def query(queryString, stopwordList):  # Get the most similar document and its similarity based on query
    ranked = rank(queryString, stopwordList)
    if not ranked:  # query not found in docs
        return ('None', 0)
    return ranked[0]


#################
#     MAIN      #
#################

def main():
    parser = argparse.ArgumentParser(
        description="Find the document that best matches a query, using tf-idf weights and cosine similarity.")
    parser.add_argument("query", help="the search query, in quotes")
    parser.add_argument("directory", help="path to the directory containing your .txt documents")
    parser.add_argument("--top", type=int, default=1, metavar="N",
                        help="print the N best matches instead of only the best one")
    args = parser.parse_args()

    if not os.path.isdir(args.directory):
        sys.exit("%s is not a directory" % args.directory)

    stopwordList = loadStopwords()
    buildIndex(args.directory, stopwordList)
    if not filenames:
        sys.exit("No .txt files found in %s" % args.directory)

    ################# Printing Output #################
    if args.top <= 1:
        print("(%s, %.12f)" % query(args.query, stopwordList))
    else:
        ranked = rank(args.query, stopwordList)
        if not ranked:
            print("(%s, %.12f)" % ('None', 0))
        for result in ranked[:args.top]:
            print("(%s, %.12f)" % result)


if __name__ == "__main__":
    main()
