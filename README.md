# ATOM

> **ATOM** is a search-based framework for multimodal long-document understanding and reasoning.


## 📌 Overview

This repository contains the implementation of **ATOM**, which focuses on:

* 📄 **Multimodal Long-Document Understanding**
  Support for document pages with both textual and visual content.

* 🧠 **Agent-based Reasoning Framework**
  Modular agents including Orchestrator, Retriever, and Reasoner.

* 🖼 **Vision-Language Integration**
  Combines visual encoders and reasoning LLMs for end-to-end inference.

* ⚙️ **Plug-and-Play Design**
  Easily replace visual backbone, embedding model, or reasoning LLM.

ATOM is designed for benchmarks such as **MMLongBench** and other multimodal QA tasks over long documents.


## 🛠 Environment

We recommend Python ≥ 3.9.

Install dependencies:

```bash
pip install -r requirements.txt
```

(Optional) Create a virtual environment:

```bash
conda create -n atom python=3.10
conda activate atom
pip install -r requirements.txt
```



## ▶️ Run

Example: Running on `MMLongBench`

```bash
DATASET_NAME="MMLongBench" ;python main_base_local.py \
  --output_prefix "${DATASET_NAME}_result" \
  --query_path "data/${DATASET_NAME}/samples.json" \
  --doc_root "data/${DATASET_NAME}/documents" \
  --image_root "data/${DATASET_NAME}/doc_pages" \
  --embedding_root "data/${DATASET_NAME}/embeddings" \
  --visual_model_url Your-URL \
  --visual_model_path Your-model-path \
  --reason_model_url  Your-URL \
  --reason_model_path Your-model-path
```

### 🔎 Argument Description

| Argument              | Description                                   |
| --------------------- | --------------------------------------------- |
| `--output_prefix`     | Prefix of output result files                 |
| `--query_path`        | Path to benchmark query file                  |
| `--doc_root`          | Directory containing document text            |
| `--image_root`        | Directory containing document page images     |
| `--embedding_root`    | Directory storing precomputed embeddings      |
| `--visual_model_url`  | API endpoint or service URL for visual model  |
| `--visual_model_path` | Local path of visual backbone (if applicable) |
| `--reason_model_url`  | API endpoint for reasoning LLM                |
| `--reason_model_path` | Local path of reasoning model                 |



## 📂 Repository Structure

```bash
.
├── data/                 # Dataset files or preprocessing scripts
├── components/           # Core source code
│   ├── agents/           # Agent modules (Orchestrator, Retriever, etc.)
│   ├── retrieval/        # Dense retrieval and reranking components
│   ├── models/           # Backbone LLM or embedding models
│   └── utils/            # Helper functions
├── configs/              # Configuration files
├── outputs/              # Inference results
├── main_base_local.py    # Main entry point
├── README.md             # Project documentation
└── requirements.txt      # Dependencies
```



## 📊 Output

Results will be saved under:

```bash
outputs/
```

Typical output includes:

* Generated answers
* Retrieved document IDs
* Intermediate reasoning traces (if enabled)



## 🧪 Supported Benchmarks

* MMLongBench
* LongDocURL
* PaperTab
* FetaTab

To add a new dataset:

1. Place dataset files under `data/NEW_DATASET_NAME/`
2. Update configuration if needed
3. Run with corresponding `DATASET_NAME`

## 📬 Contact

For questions or issues, please open an issue or contact the maintainers.
