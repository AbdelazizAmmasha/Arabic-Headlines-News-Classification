# Arabic News Headline Classification

Classifying Arabic news headlines into four topics (**politics, economy, sport, tech**) and comparing classical word embeddings with a fine-tuned **AraBERT** model.

**Best result:** fine-tuned AraBERT (`aubmindlab/bert-base-arabert`) reached **93.7% validation accuracy (0.94 weighted F1)** and **91% accuracy (0.91 weighted F1)** on a separate test set.

## Data

| Split | Headlines | Source file |
|---|---|---|
| Train | 4,000 | `News_train.xlsx` (80%) |
| Validation | 1,000 | `News_train.xlsx` (20%, `random_state=42`) |
| Test | 200 | `News_test.xlsx` |

The classes are imbalanced: in the validation split, politics has 647 headlines and tech only 14. The data files are not included in this repo.

## Arabic preprocessing

The same cleaning function is applied before every model:

- Removes punctuation, tashkeel (diacritics) and tatweel (kashida)
- Normalizes letters: إ أ ٱ آ → ا, ى → ي, ة → ه, ؤ → و, ئ → ي
- Strips common prefixes (ال, وال, بال, فال, كال, عال, هال, و)
- Removes common stopwords (من, في, على, عن, إلى, مع …)
- Collapses repeated characters (e.g. ههههه → هه)

## Results (validation set, 1,000 headlines)

| Embedding | Naive Bayes | Logistic Regression | Bi-LSTM |
|---|---|---|---|
| TF-IDF | 0.61 | 0.87 | 0.91 |
| One-hot | 0.59 | 0.86 | 0.91 |
| AraVec Word2Vec, CBOW (Wikipedia, 300-d) | 0.85 | 0.90 | 0.87 |
| AraVec Word2Vec, skip-gram (Wikipedia, 300-d) | 0.89 | **0.92** | 0.89 |
| FastText (`cc.ar.300`) | 0.88 | 0.91 | 0.91 |
| AraBERT embeddings | 0.84 | **0.92** | 0.85 |
| **Fine-tuned AraBERT** | | | **0.937** |

All values are accuracy.

**Test set (200 headlines):** fine-tuned AraBERT and AraBERT embeddings with Logistic Regression both scored **0.91 accuracy**. Fine-tuned AraBERT scored 0.88 macro F1, and the embeddings with Logistic Regression scored 0.90 macro F1.

### Fine-tuned AraBERT: per-class results (validation)

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| economic | 0.92 | 0.80 | 0.85 | 176 |
| politics | 0.94 | 0.97 | 0.96 | 647 |
| sport | 0.97 | 0.98 | 0.98 | 163 |
| tech | 0.54 | 0.50 | 0.52 | 14 |

Training setup: `BertForSequenceClassification`, 5 epochs, AdamW with a learning rate of 1e-5, batch size 32 and a max sequence length of 27 tokens.

## Error analysis

- **Tech is the weakest class.** It has only 14 validation examples, and every model scored low F1 on it. This is the main problem to fix next, for example with class weights, oversampling or more tech headlines.
- **Economy is the second-weakest class.** Its recall ranges from about 0.6 to 0.83 across the models, below politics and sport.
- **Naive Bayes struggled with sparse vectors.** It scored about 0.6 on TF-IDF and one-hot features but did much better with dense embeddings.

## Notebooks

| Notebook | What it covers |
|---|---|
| `NLP_Traditional_Word_Embedding.ipynb` | TF-IDF and one-hot features with Naive Bayes, Logistic Regression and Bi-LSTM |
| `NLP_Word2Vec.ipynb` | AraVec Word2Vec (CBOW and skip-gram) |
| `NLP_Fasttext.ipynb` | FastText Arabic vectors |
| `NLP_Bert_embedding.ipynb` | AraBERT as a feature extractor |
| `NLP_BERT_Model.ipynb` | Fine-tuning AraBERT end to end |
| `NLP_Test_Data.ipynb` | Final evaluation on the held-out test set |

## Tech stack

Python · PyTorch · Hugging Face Transformers · TensorFlow/Keras · scikit-learn · Gensim · FastText · NLTK · pandas

## How to run

1. Put `News_train.xlsx` and `News_test.xlsx` in the repo folder.
2. Install the dependencies: `pip install transformers torch tensorflow scikit-learn gensim fasttext nltk pandas openpyxl`
3. Open a notebook in Jupyter or Google Colab. A GPU is recommended for the AraBERT notebooks.

## Next steps

- Handle class imbalance (class weights or oversampling for the tech class)
- Report macro F1 alongside accuracy, because the classes are imbalanced
- Try newer Arabic models, such as AraBERT v2 or CAMeLBERT
