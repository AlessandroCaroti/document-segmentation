# GOAL

Automatic segementation find topic boundaries and split it into coherent sections. 
The input is any kind of text document (- PDF- DOCX- PPTX- TXT- MD- HTML- ecc). The procees need to be unsupervised. Topic lables wuold be apprecated even if not required, support multiple languages an there is not an known lenth, may be 90 pages like 900.

# Design

An architecture that fits your constraints is: convert any document to text, split into sentences, embed them with a multilingual sentence encoder, do TextTiling‑style unsupervised segmentation over embeddings, then optionally run an unsupervised topic model over segments to get labels.

## Core unsupervised segmentation technique

A very close match to what you want is the unsupervised model in *“Document Summarization with Text Segmentation”*, which adapts TextTiling to use BERT embeddings instead of bag‑of‑words. [arxiv](http://arxiv.org/pdf/2301.08817v1.pdf)
They compute sentence embeddings, pool them in overlapping windows, measure cosine similarity between adjacent windows, and insert segment boundaries at local minima below a threshold, tuned on a validation set but conceptually unsupervised.

A related line of work uses TopicTiling/GraphSeg with neural embeddings or topic vectors, again identifying topic shifts where similarity between neighboring blocks drops sharply. [openreview](https://openreview.net/pdf/c8ed4dbb2480283c9d3f569892b5e0985af43218.pdf)
These methods operate on raw text streams and make minimal assumptions about domain or length, so they can be applied to arbitrarily long documents (e.g., by first downsampling to paragraph or section‑level sentences for 90–900 page inputs). [openreview](https://openreview.net/pdf/c8ed4dbb2480283c9d3f569892b5e0985af43218.pdf)

## Making it multilingual and format‑agnostic

The segmentation algorithms above are language‑agnostic if you replace English BERT with a multilingual encoder such as a multilingual masked language model or sentence encoder; multilingual unsupervised segmentation has been demonstrated using masked segmental language models that transfer to low‑resource languages. [aclanthology](https://aclanthology.org/2022.acl-long.366.pdf)
Other work on multilingual topic segmentation and context modeling shows that sentence‑level neural encoders plus coherence objectives generalize across English, German and Chinese, reinforcing that the same architecture works cross‑lingually. [arxiv](http://arxiv.org/pdf/2409.06222.pdf)

Your “any kind of document” requirement is handled by a preprocessing layer: convert PDF/DOCX/PPTX/HTML/MD/TXT to a linear text stream with sentence boundaries, then feed that into the segmentation model, which only ever sees text. [arxiv](http://arxiv.org/pdf/2301.08817v1.pdf)
Because segmentation is linear in the number of sentences, in practice you can scale to hundreds of pages by operating at sentence or paragraph granularity and, if needed, doing a coarse segmentation first and refining within large segments. [openreview](https://openreview.net/pdf/c8ed4dbb2480283c9d3f569892b5e0985af43218.pdf)

## Adding topic labels (optional)

For topic labels, LDA‑style topic models over segments are commonly used and fully unsupervised. [semanticscholar](https://www.semanticscholar.org/paper/Text-segmentation-via-topic-modeling:-an-analytical-Misra-Yvon/c0a6e375817e3eab2165bde1d47c9745e25d3bbd)
Misra et al. show that modeling segments with LDA yields both boundaries and per‑segment topic distributions, which you can convert into labels via top‑\(n\) words or cluster‑level label mapping. [hal](https://hal.science/hal-01960703/document)

Adebayo et al. combine LDA topics with entity coherence to improve text segmentation quality, still in a fully unsupervised setting, and their system naturally exposes segment‑level topics you can treat as labels. [core.ac](https://core.ac.uk/download/pdf/302156966.pdf)
Hierarchical Bayesian models for topic segmentation, such as Du et al.’s structured topic model integrated with point‑wise boundary sampling, also infer segment‑level topics jointly with boundaries without supervision. [aclanthology](https://aclanthology.org/anthology-files/pdf/N/N13/N13-1019.pdf)

## Concrete pipeline you could implement

Given your constraints and toolchain, a practical pipeline would look like:

1. **Ingestion & normalization**  
   - Convert input (PDF/DOCX/PPTX/HTML/MD/TXT) to text while preserving as much layout as possible (titles, paragraphs, slide breaks).  
   - Sentence‑split (per language) to obtain a sequence of sentences \(s_1,\dots,s_n\). [arxiv](http://arxiv.org/pdf/2301.08817v1.pdf)

2. **Multilingual embeddings**  
   - Use a multilingual sentence encoder (e.g., LaBSE / multilingual MPNet / SONAR‑like encoder) to embed each sentence into a vector \(e_i\). [arxiv](http://arxiv.org/pdf/2409.06222.pdf)

3. **Unsupervised topic segmentation**  
   - Apply a TextTiling‑style algorithm over embeddings: slide overlapping windows, pool embeddings in each window, compute cosine similarity between adjacent windows, and place boundaries at valleys under a similarity threshold, as in the BERT‑based unsupervised model in *Document Summarization with Text Segmentation*. [openreview](https://openreview.net/pdf/c8ed4dbb2480283c9d3f569892b5e0985af43218.pdf)

4. **Optional: topic labeling**  
   - Treat each segment as a “document” and fit an unsupervised topic model (LDA, hierarchical topic model) over all segments; assign each segment its dominant topic and derive a label from top‑\(k\) words. [aclanthology](https://aclanthology.org/anthology-files/pdf/N/N13/N13-1019.pdf)
   - If you want crisper labels, you can cluster segment embeddings and label clusters, or combine topic words with salient entities as in the topic‑plus‑entity approach. [core.ac](https://core.ac.uk/download/pdf/302156966.pdf)

If you’d like, I can sketch pseudocode (Python) for steps 2–3 with a specific multilingual model (e.g. a HF sentence transformer) so you can plug it into your existing ingestion stack.

# Possible implementation library

Here’s how I’d break it down, step by step, and whether to use existing Python libs or roll your own.

## 1. Ingestion from PDF/DOCX/PPTX/HTML/MD/TXT

You should absolutely use existing, battle‑tested libraries here, not implement parsers yourself.

- **PDF**:  
  - Use `pdfminer.six` – robust text extraction with control over layout; single call via `extract_text(path)` for most cases. [pdfminersix.readthedocs](https://pdfminersix.readthedocs.io/en/latest/tutorial/highlevel.html)
  - Only consider a custom layer if you need very precise layout reconstruction (tables, multi-column) beyond what `pdfminer.six` or similar gives you. [glukhov](https://www.glukhov.org/documentation-tools/pdf/extract-text-from-pdf-using-pdfminer-python/)

- **DOCX**:  
  - Use `python-docx` – iterate paragraphs and tables to build a linear text representation. [pytutorial](https://pytutorial.com/extract-text-from-docx-in-python/)
  - Customize only the *mapping* from headings/paragraphs/tables to your internal “sentence” objects; do not reimplement DOCX parsing. [freaks](https://freaks.city/blogs/processing-word-documents-in-python-using-python-docx.html)

- **PPTX**:  
  - Use `python-pptx` – loop through slides and shapes, collect text from `shape.text_frame` and join into a text stream with slide markers. [medium](https://medium.com/@juanraful/extracting-text-from-powerpoint-slides-using-python-c07b1aad3ec5)
  - Again, customize only your representation (e.g., mark slide breaks), not the low‑level parsing. [clay-atlas](https://clay-atlas.com/us/blog/2024/10/04/python-extracting-text-from-ppt-using-the-python-pptx-library/)

- **HTML**:  
  - Use `BeautifulSoup` or similar to strip tags and keep block‑level structure (headings, paragraphs, list items). This is standard and not worth re‑implementing.

- **Markdown / TXT**:  
  - TXT: nothing special; just read, normalize line breaks.  
  - MD: use `markdown-it-py` or `mistune` to parse, or go simpler and treat headings (`#`, `##`) as strong break hints and otherwise process as plain text.

**Verdict:** Use libraries for all formats; you only implement a thin normalization layer that outputs a sequence of sentences plus if possible structural hints (page, slide, heading IDs).

## 2. Sentence splitting and normalization

- NLTK and spaCy both provide sentence tokenizers; spaCy in particular has good multilingual support via different language models. [medium](https://medium.com/data-science/topic-modelling-in-python-with-nltk-and-gensim-4ef03213cd21)

**Verdict:** Reuse existing tokenizers (spaCy, NLTK)

## 3. Multilingual sentence embeddings

For multilingual embeddings, the `sentence-transformers` ecosystem is the de‑facto standard.

- The `sentence-transformers` Python library lets you load a multilingual model in one line and encode sentences across many languages. [milvus](https://milvus.io/ai-quick-reference/how-do-you-use-sentence-transformers-in-a-multilingual-setting-for-example-loading-a-multilingual-model-to-encode-sentences-in-different-languages)
- Example multilingual models:
  - `paraphrase-multilingual-MiniLM-L12-v2` – supports 50+ languages. [milvus](https://milvus.io/ai-quick-reference/how-do-you-use-sentence-transformers-in-a-multilingual-setting-for-example-loading-a-multilingual-model-to-encode-sentences-in-different-languages)
  - `embaas/sentence-transformers-multilingual-e5-base` – an E5‑style multilingual model in sentence‑transformers format. [huggingface](https://huggingface.co/embaas/sentence-transformers-multilingual-e5-base)
  - `tomaarsen/xlm-roberta-base-multilingual-...` – a sentence‑transformers model covering en/ar/fr/de/es/tr/it, explicitly including Italian. [huggingface](https://huggingface.co/tomaarsen/xlm-roberta-base-multilingual-en-ar-fr-de-es-tr-it)

**Verdict:** Use `sentence-transformers` with an off‑the‑shelf multilingual model. TODO: picking and configuring the model.

## 4. Unsupervised segmentation over embeddings

This is the one place where you implement the logic yourself, on top of standard components.

- **Off‑the‑shelf algorithm:**  
  - NLTK exposes `TextTilingTokenizer` for lexical cohesion–based topical segmentation, but it operates over tokens (bag‑of‑words) rather than embeddings. [nltk](https://www.nltk.org/api/nltk.tokenize.texttiling.html)
  - It implements the whole pipeline: pseudosentences, block similarity scores, valley detection, and boundary placement. [medium](https://medium.com/blue-orange-digital/document-chunking-guided-journey-midway-camp-with-texttiling-162800e08503)

- **Embedding‑based variant (what you want):**  
  - The BERT‑based unsupervised segmentation approaches in the literature adapt TextTiling’s idea but replace bag‑of‑words with sentence/segment embeddings and cosine similarity over windows. [arxiv](http://arxiv.org/pdf/2301.08817v1.pdf)
  - There is no widely adopted, pip‑installable “bert‑texttiling” style library that’s as standardized as NLTK’s TextTiling; most papers show custom code built on generic libraries (PyTorch, HuggingFace, sentence-transformers). [arxiv](http://arxiv.org/pdf/2301.08817v1.pdf)

Given that, the practical route is:

- Use `sentence-transformers` to get sentence vectors. [sbert](https://www.sbert.net/README.html)
- Implement, in your own module:
  - windowing over sequences of embeddings,  
  - computation of similarity between adjacent windows,  
  - smoothing and valley detection,  
  - rules for thresholding and minimal segment size.

This is maybe a few dozen lines of NumPy/PyTorch and gives you full control (e.g., support 900‑page docs via hierarchical segmentation).

**Verdict:**  
- For embedding‑based, multilingual segmentation, it’s better to implement the algorithm from scratch on top of sentence-transformers, reusing TextTiling as conceptual guidance rather than code.

## 5. Topic labeling (optional but nice to have)

Here you can stand on the shoulders of existing topic‑modeling and clustering packages.

- **LDA / classical topic models:**  
  - `gensim` provides LDA and other topic models widely used in Python NLP. [medium](https://medium.com/@piyushkashyap045/topic-modeling-with-latent-dirichlet-allocation-lda-d2ab3fcfba68)
  - Standard workflow: build a corpus from your segments, fit an LDA model, and inspect the top words per topic to derive human‑readable labels. [medium](https://medium.com/analytics-vidhya/topic-modeling-using-gensim-lda-in-python-48eaa2344920)

- **Embedding‑aware topic models (e.g., BERTopic):**  
  - BERTopic (not in the snippets above but commonly used) builds topics via clustering of embeddings + class‑based TF‑IDF for interpretable labels; it plugs directly into sentence-transformers embeddings.  
  - This is especially convenient if you already have high‑quality multilingual embeddings, since it can capture cross‑lingual semantic similarity better than pure LDA on Bag‑of‑Words.

Given you’ll have segment‑level text and embeddings, you can either:

- Feed segment texts into `gensim` LDA and map each segment to its dominant topic. [medium](https://medium.com/@piyushkashyap045/topic-modeling-with-latent-dirichlet-allocation-lda-d2ab3fcfba68)
- Or cluster segment embeddings (e.g., HDBSCAN) and run a TF‑IDF / c-TF‑IDF over texts per cluster to derive labels – effectively what BERTopic does.

**Verdict:** Reuse existing libraries (`gensim` and/or BERTopic) for topic modeling and labeling; there is no good reason to implement LDA or clustering from scratch in 2026.

## 6. Summary of “reuse vs implement”

- **Document parsing (PDF, DOCX, PPTX, HTML, MD, TXT):** use `pdfminer.six`, `python-docx`, `python-pptx`, BeautifulSoup/markdown parsers; implement only the normalization to a linear sentence stream with structural hints.
- **Sentence splitting:** reuse spaCy/NLTK.
- **Multilingual embeddings:** use `sentence-transformers` with a multilingual model (e.g., multilingual‑e5, XLM‑R based, or paraphrase‑multilingual).
- **Segmentation algorithm:** implement your own TextTiling‑style logic over embeddings (windowing, cosine similarity, valley detection). NLTK’s TextTiling is usable but limited to lexical cohesion; for your multilingual, embedding‑based goal, a custom implementation is preferable. [nltk](https://www.nltk.org/api/nltk.tokenize.texttiling.html)
- **Topic labeling:** reuse `gensim` LDA or BERTopic for unsupervised topics and label extraction; don’t reimplement topic models or clustering. [medium](https://medium.com/data-science/topic-modelling-in-python-with-nltk-and-gensim-4ef03213cd21)