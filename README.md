# Corrective Retrieval Augmented Generation (CRAG)

A from-scratch implementation of the paper:

> **Corrective Retrieval Augmented Generation**
> Shi-Qi Yan, Jia-Chen Gu, Yun Zhu, Zhen-Hua Ling
> arXiv: [2401.15884](https://arxiv.org/abs/2401.15884) | ICLR 2025

---

## What is CRAG?

Standard RAG pipelines blindly feed retrieved documents into the LLM regardless of their relevance. CRAG addresses this fundamental weakness by introducing a **self-correction mechanism** that evaluates retrieval quality before generation.

The core idea: assign each retrieved document a confidence score, then trigger one of three actions:

| Action | Condition | Behavior |
|---|---|---|
| **Correct** | Score ≥ upper threshold | Use retrieved docs directly |
| **Incorrect** | Score ≤ lower threshold | Discard docs, fall back to web search |
| **Ambiguous** | In between | Combine refined docs + web search |

Beyond routing, CRAG introduces a **decompose-then-recompose** algorithm: retrieved documents are split into fine-grained strips, each strip is independently scored for relevance, and only the relevant strips are recomposed into the final context — eliminating noise that would otherwise mislead the generator.

---

## Architecture

```
Question
   │
   ▼
[Retrieve]  ──── FAISS vector store (HuggingFace embeddings)
   │
   ▼
[Evaluate]  ──── LLM-based relevance scoring per document
   │
   ├── CORRECT   ──────────────────────────────────┐
   │                                               │
   ├── AMBIGUOUS ──► [Refine] ──► [Web Search] ───┤
   │                  │                            │
   └── INCORRECT ─────┘                            │
                                                   ▼
                                             [Generate]
                                                   │
                                                   ▼
                                               Answer
```

**Refine node** (decompose-then-recompose):
```
Document → Split into strips → [KeepOrDrop per strip] → Recompose kept strips
```

---

## Implementation Stack

| Component | Choice | Reason |
|---|---|---|
| Orchestration | LangGraph | Native state machine, conditional edges |
| LLM | Groq — `llama-3.3-70b-versatile` | Free tier, fast inference |
| Embeddings | HuggingFace `all-MiniLM-L6-v2` | Local, no API cost |
| Vector Store | FAISS | Lightweight, in-memory |
| Web Search | Tavily | Clean API, LangChain native |
| Documents | PyPDF | Load local PDF knowledge base |

---

## Project Structure

```
CRAG/
├── CRAG.ipynb          # Full implementation notebook
├── requirements.txt    # Dependencies
├── .env                # API keys (not committed)
└── documents/          # Knowledge base PDFs
    ├── book1.pdf
    ├── book2.pdf
    └── book3.pdf
```

---

## Setup

```bash
git clone <repo>
cd CRAG
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file:
```
GROQ_API_KEY=your_groq_api_key
TAVILY_API_KEY=your_tavily_api_key
```

Both APIs offer free tiers — no cost to run this.

Then open and run `CRAG.ipynb`.

---

## Key Design Decisions

**Threshold-based routing** — rather than binary relevant/irrelevant, the ambiguous zone (`0.3 < score < 0.7`) triggers a hybrid strategy combining the best of both local retrieval and web search.

**Strip-level refinement** — document-level relevance scoring is too coarse. A paragraph that contains one relevant sentence and four irrelevant ones still poisons the context. CRAG's strip-level `KeepOrDrop` evaluation solves this.

**LangGraph state machine** — each CRAG stage (retrieve, evaluate, refine, web search, generate) is a discrete node with explicit state transitions, making the control flow transparent and easy to modify.

---

## References

- Yan et al. (2024). *Corrective Retrieval Augmented Generation.* arXiv:2401.15884
- Lewis et al. (2020). *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.* NeurIPS 2020
- LangGraph documentation: https://langchain-ai.github.io/langgraph/
