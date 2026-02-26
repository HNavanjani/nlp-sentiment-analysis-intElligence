=================================================================
NLP: SENTIMENT ANALYSIS & TOPIC MODELING
Twitter Borderlands Dataset
=================================================================

End-to-end NLP pipeline on gaming tweets covering traditional and
Transformer-based sentiment analysis, traditional and Transformer-based
topic modeling, and LLM exploration.

-----------------------------------------------------------------
TABLE OF CONTENTS
-----------------------------------------------------------------

  1.  Project Overview
  2.  Dataset
  3.  Preprocessing
  4.  Section 3 — Traditional Sentiment Analysis (TF-IDF + Naive Bayes)
  5.  Section 5 — Transformer Sentiment Analysis (DistilBERT)
  6.  Section 6 — Traditional Topic Modeling (LDA)
  7.  Section 8 — Transformer Topic Modeling (BERTopic)
  8.  Section 9 — LLM Exploration
  9.  Results Summary
 10.  Key Findings
 11.  Limitations & Future Improvements
 12.  Technologies

-----------------------------------------------------------------
1. PROJECT OVERVIEW
-----------------------------------------------------------------

This notebook implements a full NLP pipeline on a Twitter dataset of
Borderlands gaming tweets. It compares traditional machine learning
approaches (TF-IDF + Multinomial Naive Bayes, LDA) against Transformer-
based approaches (DistilBERT, BERTopic) for both sentiment classification
and topic modeling. A final section explores open-source LLMs including
BART, DistilBERT-SQuAD, and GPT-2 applied to the same domain.

  Sections completed:
  ✓ Section 1  — Library Imports & Dataset Loading
  ✓ Section 2  — Data Cleaning & Preprocessing
  ✓ Section 3  — Traditional Sentiment Analysis (TF-IDF + NB)
  ✓ Section 4  — Visualizations for Sentiment Analysis
  ✓ Section 5  — Transformer Sentiment Analysis (DistilBERT)
  ✓ Section 6  — Traditional Topic Modeling (LDA)
  ✓ Section 7  — Visualizations for Topic Modeling
  ✓ Section 8  — Transformer Topic Modeling (BERTopic)
  ✓ Section 9  — LLM Exploration
  ✓ Section 10 — Final Summary & Conclusions

-----------------------------------------------------------------
2. DATASET
-----------------------------------------------------------------

  Source          : Twitter — Borderlands gaming tweets
  Raw records     : 198
  After cleaning  : 195 (3 removed — empty after preprocessing)
  Classes         : Positive = 130 (66.67%) | Negative = 65 (33.33%)
  Imbalance ratio : 2:1 (Positive:Negative)
  Entity          : Single domain — Borderlands franchise only
  Missing values  : None across all four columns

  Class encoding:
    Positive → 1 : 130 records
    Negative → 0 :  65 records

  Note: Near-duplicate tweets are present in the dataset (e.g. multiple
  near-identical variations of "im getting on borderlands and i will
  murder you all"). This is flagged as a data quality issue that
  artificially inflates performance metrics.

-----------------------------------------------------------------
3. PREPROCESSING
-----------------------------------------------------------------

  Pipeline (applied in Section 2):
    1. Lowercase all text
    2. Remove URLs
    3. Remove special characters and punctuation
    4. Tokenization
    5. Stop word removal (NLTK English stop words — 198 total)
    6. Lemmatization (WordNet lemmatizer)
    7. Remove rows where cleaned text is empty (3 rows removed)

  Vocabulary stats:
    Raw vocabulary size     : 737 unique tokens
    Cleaned vocabulary size : 450 unique tokens
    Reduction               : 287 tokens removed (38.9%)

  Token count statistics after preprocessing:
    Mean tokens per tweet   : 10.71
    Median tokens per tweet :  8.00
    Min tokens              :     1
    Max tokens              :    34
    Std tokens              :  7.72

  Token count by sentiment:
    Negative — mean: 11.14 | median: 9.0 | min: 1 | max: 28
    Positive — mean: 10.50 | median: 7.0 | min: 1 | max: 34

  Before vs After example (Tweet 1):
    Raw      : "im getting on borderlands and i will murder you all"
    Cleaned  : "getting borderland murder"

-----------------------------------------------------------------
4. SECTION 3 — TRADITIONAL SENTIMENT ANALYSIS (TF-IDF + NAIVE BAYES)
-----------------------------------------------------------------

  Train/Test Split:
    Total samples   : 195
    Training set    : 156 samples (80.0%)
    Test set        :  39 samples (20.0%)
    Split method    : stratify=y (preserved 2:1 class ratio in both sets)
    Training set    : Positive 104 (66.7%) | Negative 52 (33.3%)
    Test set        : Positive  26 (66.7%) | Negative 13 (33.3%)

  TF-IDF Parameters:
    max_features    : 5000
    ngram_range     : (1, 2) — unigrams + bigrams
    min_df          : 5 (term must appear in ≥5 documents)
    max_df          : 0.7 (term must appear in ≤70% of documents)
    Vocabulary size : 166 features (learned from training set)
    Matrix shape    : (156, 166)
    Matrix sparsity : 95.17% sparse

  Top 15 highest mean TF-IDF features (training set):
    1   borderland           0.137520
    2   fuck                 0.049093
    3   good                 0.047440
    4   game                 0.047416
    5   best                 0.042771
    6   fun                  0.041352
    7   really               0.040454
    8   one                  0.035097
    9   stream               0.034509
    10  get                  0.031401
    11  make                 0.030243
    12  bitch                0.029852
    13  got                  0.029696
    14  end                  0.029213
    15  borderland good      0.028852

  Multinomial Naive Bayes Parameters:
    Classifier      : MultinomialNB
    Alpha (smooth)  : 0.1
    Classes         : ['Negative', 'Positive']
    Training size   : 156 samples

  Results (test set — 39 samples):
    Overall Accuracy : 89.74%

    Classification Report:
      Class       Precision   Recall   F1-score   Support
      Negative     1.00        0.69     0.82        13
      Positive     0.87        1.00     0.93        26
      Macro avg    0.93        0.85     0.87        39
      Weighted avg 0.91        0.90     0.89        39

    Confusion Matrix:
      True Negatives  (TN) :  9  — Negative correctly predicted Negative
      False Positives (FP) :  4  — Negative incorrectly predicted Positive
      False Negatives (FN) :  0  — Positive incorrectly predicted Negative
      True Positives  (TP) : 26  — Positive correctly predicted Positive

-----------------------------------------------------------------
5. SECTION 5 — TRANSFORMER SENTIMENT ANALYSIS (DISTILBERT)
-----------------------------------------------------------------

  Model    : distilbert-base-uncased-finetuned-sst-2-english
  Task     : Sentiment analysis (binary: POSITIVE / NEGATIVE)
  Pre-trained on : Stanford Sentiment Treebank (movie reviews)
  Fine-tuning on Borderlands data : None — zero-shot cross-domain
  Evaluation set : Full dataset (195 samples — no train/test split)
  Input    : Raw tweet text (no manual preprocessing required)

  Results (full dataset — 195 samples):
    Overall Accuracy : 81.03%

    Classification Report:
      Class       Precision   Recall   F1-score   Support
      Negative     0.6429      0.9692   0.7733      65
      Positive     0.9794      0.7308   0.8372     130
      Macro avg    0.8111      0.8500   0.8053     195
      Weighted avg (macro F1) : 0.81

    Confusion Matrix errors:
      False Negatives (FN) : 35  — Positive predicted as Negative
      False Positives (FP) :  2  — Negative predicted as Positive

  Confidence statistics:
    Mean confidence (correct predictions)   : 0.9868
    Mean confidence (incorrect predictions) : 0.9640

  Model comparison:
    Metric                    Naive Bayes (NB)   DistilBERT
    Accuracy                  89.74%             81.03%
    Negative Precision        1.0000             0.6429
    Negative Recall           0.6923             0.9692
    Positive Precision        0.8667             0.9794
    Positive Recall           1.0000             0.7308
    Macro F1                  0.87               0.81
    Training required         Yes                No (pre-trained)
    Preprocessing required    Yes (full pipeline) No (raw text)
    Evaluation set            Test set (39)      Full dataset (195)
    Domain                    In-domain          Zero-shot cross-domain
    Error type                4 FP (Neg→Pos)     35 FN (Pos→Neg)
    Mean confidence (correct) 0.9545             0.9868
    Mean confidence (wrong)   0.7235             0.9640

-----------------------------------------------------------------
6. SECTION 6 — TRADITIONAL TOPIC MODELING (LDA)
-----------------------------------------------------------------

  CountVectorizer Parameters:
    max_features : 500
    ngram_range  : (1,1) — unigrams only
    min_df       : 3 documents
    max_df       : 85%
    Vocabulary size : 259 terms
    DTM shape       : (195, 259)
    DTM sparsity    : 96.42% sparse

  LDA Parameters:
    n_components (topics) : 5
    random_state          : 42
    max_iter              : 20
    learning_method       : batch
    doc_topic_prior (α)   : 0.1
    topic_word_prior (β)  : 0.01
    Log likelihood        : −10012.51
    Perplexity            : 210.31

  Top 10 words per topic:
    Topic 1 : borderland | fun | stream | closer | playing | end | finally | thank | already | night
    Topic 2 : borderland | game | fuck | make | stream | fun | play | almost | good | forward
    Topic 3 : best | one | heard | platinum | stupid | come | man | asshole | bang | goddess
    Topic 4 : borderland | really | good | got | kill | finish | actually | session | experience | first
    Topic 5 : drop | borderland | get | really | something | mayhem | bitch | coming | seems | fuck

  Topic distribution across all 195 tweets:
    Topic 1 :  49 tweets (25.1%)
    Topic 2 :  56 tweets (28.7%)  ← largest
    Topic 3 :  27 tweets (13.8%)  ← smallest
    Topic 4 :  29 tweets (14.9%)
    Topic 5 :  34 tweets (17.4%)

  Topic probability statistics:
    Mean   : 0.9076
    Median : 0.9467
    Min    : 0.2000
    Max    : 0.9864

  Topic distribution by sentiment:
    Topic   Negative   Positive   Total
    1            8         41       49
    2           21         35       56
    3            8         19       27
    4           12         17       29
    5           16         18       34

  Sentiment purity:
    Most Positive topic : Topic 1 — 83.7% Positive
    Most Negative topic : Topic 5 — 47.1% Negative (least pure)
    No topic achieves 100% sentiment purity with LDA.

-----------------------------------------------------------------
7. SECTION 8 — TRANSFORMER TOPIC MODELING (BERTOPIC)
-----------------------------------------------------------------

  Embedding model : sentence-transformers/all-MiniLM-L6-v2
  Embedding size  : 384 dimensions per document
  Embedding time  : 0.56 seconds (195 tweets)
  Fitting time    : 30.52 seconds
  Input           : cleaned_text (stop words removed)

  BERTopic pipeline:
    Stage 1 — Sentence embeddings  : all-MiniLM-L6-v2 (384-d vectors)
    Stage 2 — Dimensionality reduction : UMAP
    Stage 3 — Clustering           : HDBSCAN
                                     (initial clusters: 27, reduced to 6)
    Stage 4 — Topic representation : c-TF-IDF per cluster

  Topics found: 5 (+ outlier topic -1)

  Topic information:
    Topic -1 (Outlier) : 13 docs (6.7%)   — no clear topic
    Topic  0           : 147 docs (75.4%) — General Borderlands Discussion
    Topic  1           :  17 docs (8.7%)  — Character/Gaming Excitement
    Topic  2           :   6 docs (3.1%)  — CEO Bonus Complaint
    Topic  3           :   6 docs (3.1%)  — Profit/Budget Criticism
    Topic  4           :   6 docs (3.1%)  — Movie Hype

  Top words per topic:
    Topic 0 : borderland(0.088) | fun(0.043) | stream(0.042) | good(0.039) | really(0.038)
    Topic 1 : lovely(0.409) | goddess(0.409) | meet(0.409) | one(0.368) | yessssssss(0.344)
    Topic 2 : bonus(0.597) | complaint(0.597) | ceo(0.597) | submit(0.437) | staff(0.348)
    Topic 3 : profit(0.445) | expected(0.445) | budget(0.387) | due(0.326) | wise(0.326)
    Topic 4 : movie(0.851) | hyped(0.851) | yoooooooooo(0.716) | actually(0.558)

  Topic distribution by sentiment:
    Topic    Negative   Positive   Total
    -1 (out)       8          5      13
    0             40        107     147
    1              5         12      17
    2              6          0       6   ← 100% Negative
    3              6          0       6   ← 100% Negative
    4              0          6       6   ← 100% Positive

  Sentiment-pure topics: 3 (Topics 2, 3, 4)

  BERTopic vs LDA comparison:
    Metric                   LDA              BERTopic
    Approach                 Probabilistic    Embedding + Cluster
    Preprocessing needed     Yes (CountVec)   Minimal
    Handles synonyms         No               Yes (semantic)
    Outlier documents        None             13 (6.7%)
    Topic representation     Word probs       c-TF-IDF scores
    Number of topics found   5                5
    Sentiment-pure topics    0                3

-----------------------------------------------------------------
8. SECTION 9 — LLM EXPLORATION
-----------------------------------------------------------------

  Part A — Open-Source LLM Landscape overview (printed summary only)

  Part B — Zero-Shot Classification
    Model : facebook/bart-large-mnli
    Task  : Classify tweets into custom labels without any training
    Candidate labels : gameplay | complaint | streaming | excitement |
                       character discussion
    Sample results:
      "im getting on borderlands and i will murder..." → complaint (0.3207)
      "Your CEO isn't paying his staff their bonus..." → complaint (0.7608)
      "WE FINALLY FINISHED BORDERLANDS 3! Thank you..." → excitement (0.4547)
      "YOOOOOOOO I am so hyped for this movie!!!"       → excitement (0.9397)
      "why does every man in borderlands have slick..." → complaint (0.7150)

  Part C — Extractive Question Answering
    Model   : distilbert-base-cased-distilled-squad
    Task    : Extract answers from a given context passage
    Results:
      Question                                  Answer                          Score
      What do players enjoy doing?              streaming Borderlands on Twitch  0.3652
      What complaints have players made?        the CEO not paying staff bonuses  0.4021
      What generated excitement among fans?     A Borderlands movie               0.5501

  Part D — Text Generation
    Model  : gpt2
    Task   : Autoregressive text generation
    Sample prompt and output:
      Prompt    : "Borderlands 3 is a great game because"
      Generated : "...of all the different gameplay modes, but it's also a
                   great game for the younger crowd. The graphics are stunning
                   and the gameplay is fun and polished..."
    Note: GPT-2 generated factually inaccurate content about Borderlands.

  Part E — Full NLP Pipeline Model Comparison
    Task                         Model                       Approach
    Sentiment (traditional)      TF-IDF + MultinomialNB      Bag of words
    Sentiment (transformer)      DistilBERT-SST2             Self-attention
    Topic modeling (traditional) LDA (sklearn)               Probabilistic
    Topic modeling (transformer) BERTopic + MiniLM           Semantic embedding
    Zero-shot classification     BART-large-MNLI             Natural language inference
    Question answering           DistilBERT-SQuAD            Extractive QA
    Summarization                BART-large-CNN              Seq2seq generation
    Sentence embeddings          all-MiniLM-L6-v2            Contrastive learning

  Part F — Accessing Larger LLMs (code examples shown for Llama 3,
           DeepSeek, Qwen2.5, LLaVA, and 4-bit quantization)

-----------------------------------------------------------------
9. RESULTS SUMMARY
-----------------------------------------------------------------

── Sentiment Analysis ──────────────────────────────────────

  Metric                    Naive Bayes (NB)   DistilBERT
  Accuracy                  89.74%             81.03%
  Negative Precision        1.0000             0.6429
  Negative Recall           0.6923             0.9692
  Positive Precision        0.8667             0.9794
  Positive Recall           1.0000             0.7308
  Macro F1                  0.87               0.81
  Evaluation set            Test set (39)      Full dataset (195)
  Error type                4 FP (Neg→Pos)     35 FN (Pos→Neg)
  Mean confidence (correct) 0.9545             0.9868
  Mean confidence (wrong)   0.7235             0.9640

── Topic Modeling ──────────────────────────────────────────

  Metric                   LDA              BERTopic
  Algorithm                EM (probabilistic) UMAP + HDBSCAN
  Feature input            Count vectors    384-d embeddings
  Vocabulary               259 terms        N/A (dense vectors)
  Topics found             5                5 + outlier (-1)
  Outlier docs             0                13 (6.7%)
  Largest topic            T2: 56 (28.7%)   T0: 147 (75.4%)
  Smallest topic           T3: 27 (13.8%)   T2/T3/T4: 6 (3.1%)
  Most Negative topic      T5: 47.1% Neg    T2/T3: 100% Neg
  Most Positive topic      T1: 83.7% Pos    T4: 100% Pos
  Sentiment-pure topics    0                3 (T2, T3, T4)
  Mean topic confidence    0.9076           N/A (hard cluster)
  Handles synonyms         No               Yes (semantic)

-----------------------------------------------------------------
10. KEY FINDINGS
-----------------------------------------------------------------

  FINDING 1 — Domain matters more than architecture for sentiment:
    Naive Bayes (89.74%) outperformed DistilBERT (81.03%) on this dataset
    despite being architecturally simpler. NB was trained on Borderlands
    tweets and learned gaming violence language (kill, murder) as Positive
    context. DistilBERT was pre-trained on movie reviews — it correctly
    identifies "murder" as negative in general English but wrongly in
    gaming. Fine-tuning DistilBERT on Borderlands data is expected to
    resolve this and outperform NB significantly.

  FINDING 2 — Opposite error patterns are complementary:
    NB:         0 False Negatives, 4 False Positives (Positive bias)
    DistilBERT: 35 False Negatives, 2 False Positives (Negative bias)
    An ensemble combining both models could leverage NB's perfect Positive
    recall with DistilBERT's near-perfect Negative recall to produce a
    stronger combined classifier.

  FINDING 3 — DistilBERT is confidently wrong, NB is uncertainly wrong:
    NB incorrect mean confidence    : 0.7235 (uncertain — detectable)
    DistilBERT incorrect confidence : 0.9640 (certain — harder to detect)
    NB's errors are easier to catch via confidence thresholding.
    DistilBERT's domain mismatch errors appear indistinguishable from
    correct high-confidence predictions.

  FINDING 4 — BERTopic discovers sentiment-pure clusters LDA cannot:
    LDA best topic sentiment purity : 83.7% (Topic 1)
    BERTopic found 3 perfectly pure topics (100% Neg / 100% Pos).
    Topics 2 and 3 (CEO complaint, profit criticism) are 100% Negative.
    Topic 4 (movie hype) is 100% Positive — discovered with no labels.
    Semantic clustering outperforms probabilistic topic modeling for
    actionable brand monitoring on structured complaint content.

  FINDING 5 — Small dataset limits both models significantly:
    195 tweets is insufficient for robust NLP. Near-duplicate content
    inflates NB performance metrics artificially. BERTopic assigned 75.4%
    of documents to one general topic (T0) due to insufficient data density.
    A production-grade system would require thousands of tweets across
    multiple entities for reliable generalisation.

  FINDING 6 — Zero-shot LLMs fail on domain-specific gaming language:
    BART zero-shot labelled "im getting on borderlands and i will murder
    you all" as complaint (0.32 confidence — near random). GPT-2 generated
    factually incorrect content about Borderlands. Without domain
    adaptation, general LLMs struggle with gaming community language,
    slang, and context-dependent expressions.

-----------------------------------------------------------------
11. LIMITATIONS & FUTURE IMPROVEMENTS
-----------------------------------------------------------------

  Limitations:
    1. Small dataset (195 tweets) — insufficient for generalisation
    2. Single entity (Borderlands only) — cannot generalise to other games
    3. Near-duplicate tweets — inflate performance metrics artificially
    4. Binary sentiment only — real datasets include Neutral and Irrelevant
    5. DistilBERT not fine-tuned on domain — zero-shot cross-domain only
    6. LDA topic count (n=5) chosen manually — optimal k not validated
    7. BERTopic dominated by one large cluster — dataset too small
    8. No temporal analysis — tweet sentiment trends over time not studied

  Future Improvements:
    1. Fine-tune DistilBERT on Borderlands training data
       → Expected to resolve gaming language domain mismatch
       → Likely to outperform NB significantly after fine-tuning

    2. Collect more diverse data across multiple gaming entities
       → Multi-entity dataset enables cross-domain generalisation
       → More data enables BERTopic to find finer-grained clusters

    3. Expand to 4-class sentiment (Positive/Negative/Neutral/Irrelevant)
       → The full Twitter training dataset includes all 4 classes
       → Better reflects real-world social media sentiment distribution

    4. Add ensemble model combining NB + DistilBERT predictions
       → NB: strong Positive recall | DistilBERT: strong Negative recall
       → Voting ensemble expected to improve both precision and recall

    5. Optimise LDA topic count using coherence scores
       → Automated search over k=2..10 with coherence metric
       → Data-driven topic count selection vs manual choice

    6. Fine-tune BERTopic embedding model on gaming text
       → Replace all-MiniLM with a domain-adapted sentence transformer
       → Better semantic clustering for gaming-specific vocabulary

    7. Add temporal analysis — tweet sentiment over time
       → Track sentiment trends around game releases and announcements
       → Time series visualisation of topic prevalence over days/weeks

    8. Explore larger LLMs for gaming sentiment
       → Fine-tune Llama 3 8B or Qwen2.5 7B on gaming tweet corpus
       → Instruction-tuned LLMs with gaming context expected to
          outperform all models evaluated in this notebook

-----------------------------------------------------------------
12. TECHNOLOGIES
-----------------------------------------------------------------

  Core Libraries:
    pandas     — data manipulation
    numpy      — numerical operations
    matplotlib — visualization
    seaborn    — visualization
    nltk       — stopwords, WordNet lemmatizer (omw-1.4)
    scikit-learn — TfidfVectorizer, CountVectorizer,
                   MultinomialNB, LatentDirichletAllocation,
                   train_test_split, metrics
    transformers — DistilBERT, BART, DistilBERT-SQuAD, GPT-2 pipelines
    bertopic     — BERTopic topic modeling
    sentence-transformers — all-MiniLM-L6-v2 embeddings
    wordcloud    — word cloud visualizations
    pyLDAvis     — LDA interactive visualization

  Models used:
    distilbert-base-uncased-finetuned-sst-2-english  — sentiment (Section 5)
    sentence-transformers/all-MiniLM-L6-v2           — embeddings (Section 8)
    facebook/bart-large-mnli                         — zero-shot (Section 9B)
    distilbert-base-cased-distilled-squad            — QA (Section 9C)
    gpt2                                             — text generation (Section 9D)

=================================================================
END OF README
=================================================================