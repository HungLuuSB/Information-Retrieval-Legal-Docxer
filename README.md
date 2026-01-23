# Legal Search & Classification Engine (LSCE)

**LSCE** is a modular Information Retrieval and Machine Learning system designed to ingest, process, search, and classify European Union legal documents. Built on the **LexGLUE (EUR-Lex)** dataset, it combines a Boolean/BM25 search engine with a Multi-Label Classifier to provide precise legal document retrieval.

---

## Key Features

### 1. Information Retrieval Core
* **Hybrid Search:** Implements the **Boolean Model** (AND, OR, NOT) for strict filtering and **BM25** for relevance ranking.
* **Inverted Indexing:** Optimized indexing structure for fast keyword lookups across thousands of documents.
* **Advanced Preprocessing:** Utilizes NLP pipelines for lemmatization, stopword removal, and token normalization.

### 2. Intelligent Classification
* **Multi-Label Classification:** Automatically categorizes legal texts into domain-specific topics (e.g., *Tax Law*, *Agriculture*, *Competition Law*) using Supervised Learning (SVM/Naive Bayes).
* **Semantic Vectorization:** leverages **Sentence-Transformers** to create dense vector embeddings for downstream ML tasks.

### 3. Modern Web Interface
* **RESTful API:** A high-performance backend built with **FastAPI**.
* **Responsive UI:** A clean, user-friendly web interface for searching documents and viewing classification tags.

---

## Installation & Setup

Follow these steps to set up the development environment.

### 1. Prerequisites
* **Python 3.9+**: Verify with `python --version`.
* **Git**: Verify with `git --version`.

### 2. Clone the Repository
```bash
git clone https://github.com/HungLuuSB/Information-Retrieval-Legal-Docxer.git
cd Information-Retrieval-Legal-Docxer
```

### 3. Virtual Environment (Critical)
Create and activate a virtual environment to isolate dependencies.

#### Windows (Powershell):
```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```
#### MacOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```
### 4. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Download NLP Models
```bash
python -m spacy download en_core_web_sm
```

---

## Usage Guide

The system execution is divided into three phases.

### Phase 1: Data Pipeline

Download and process the data before running the search engine.

1. **Download Raw Data:**
```bash
python src/core/data_loader.py
```

2. **Preprocess Corpus:**
```bash
python src/core/perprocessing.py
```

3. **Generate Embeddings:**
```bash
python src/core/vectorizer.py
```

### Phase 2: Building the Search Engine

### Phase 3: Lanch Web App

---

## Tech Stack
* **Language**: Python 3.9+
* **Web Framework:** FastAPI, Uvicorn, Jinja2
* **Data Processing**: Pandas, Numpy
* **NLP & ML:** spaCy, Scikit-Learn, Sentence-Transformers
* **Data Source:** HuggingFace Datasets (`lex_glue`)

---

## Contributors

## License
