# Company-Risk-Brief-RAG

> **Work in progress.** The tables are still empty: the briefs of the measurement are being written.

An analyst who reads an annual report asks two things: what changed since last year, and where does the report say that?
A summary by a language model sounds right either way, so this project writes a short brief in which every sentence was
checked against its source, and measures how many sentences still say something that the source does not.

This is a summary of public reports, not investment advice.

<!-- headline -->
<!-- /headline -->

```mermaid
flowchart LR
    R[(Annual reports<br>of three years)] --> C[Compare the risks<br>of two years, in code]
    R --> S[Hybrid search<br>in Qdrant]
    C --> M[Language model<br>writes sentences<br>and names sources]
    S --> M
    M --> N[Numbers:<br>looked up in the<br>source, in code]
    N --> K[Meaning:<br>small checker<br>model]
    K -->|passes| B[Brief with links]
    K -->|fails| X["“No source found.”"]
    N -->|fails| X
    X --> B
```

## Results

Ten companies, one brief each, written by `qwen3.5:4b`, a small open model on a machine without a graphics card. The
brackets are 95% intervals.

<!-- setups -->
<!-- /setups -->

<!-- findings -->
<!-- /findings -->

The labels were given sentence by sentence by an AI assistant, without seeing what the checker had said, by reading the
cited passage and searching the reports. Method and checker were fixed on four other companies before the first brief of
the test was written.

## A real brief

The first company of the test, not a chosen one, exactly as the program printed it.

<details open>
<summary>NXP Semiconductors, report filed in 2025</summary>

<!-- example -->
<!-- /example -->

</details>

## Run it

```bash
uv sync --extra llm
uv run brief changes NXP          # what changed in the risks, without a language model
uv run brief write NXP            # the brief, with Ollama and qwen3.5:4b
```

| Command | What it does |
|---|---|
| `brief changes NXP` | Risks that are new, removed or changed since the report before |
| `brief write NXP` | The brief, only with sentences that passed the check. `--stored` checks the draft of the measurement again and needs no language model |
| `brief checklist NXP` | Twelve points such as a lawsuit, a large customer or a change of auditor, each with a quote or "Not found in the report." |
| `brief draft`, `brief score` | Write the briefs of the measurement, then score them |
| `brief report`, `brief check` | Write the tables of this file from `evals/results`, or fail if they do not match |

The first run downloads the reports of the company (about 0.4 MB each) and two small models (170 MB). By default Qdrant
runs inside the program. Set `QDRANT_URL` to use a server. `brief --help` lists the 14 companies.

## Bring your own model

`brief changes` and all checks need no language model. For the brief, copy `.env.example` to `.env`. Three ways to
fill it in:

```bash
# 1. Default: a free model on your own computer, through Ollama. No key.
LLM_PROVIDER=ollama
LLM_MODEL=qwen3.5:4b

# 2. OpenAI, or any service or local server with the same interface
LLM_PROVIDER=openai
LLM_MODEL=the-model-id-of-your-service
OPENAI_BASE_URL=https://your-service.example/v1   # leave empty for OpenAI itself
OPENAI_API_KEY=your-key

# 3. Anthropic. An empty LLM_MODEL takes the default of the code.
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-key
```

The tables in this file were measured with `qwen3.5:4b`. To write the same briefs with another model, run
`uv run brief draft`. Its sentences need new labels before they can be scored. Tests run every path against a fake
server, but no other model was measured.

## How it works

**What changed.** Code decides, the language model only words it. Every sentence of one year looks for its best
counterpart anywhere in the risk section of the other year, by the share of words that both have. Rare words weigh
more, and all numbers count as the same word, so an updated amount is no new risk. A risk of which most words have no
counterpart is new. The same rule with the years swapped finds removed risks.

**The brief.** Four parts with fixed names: what changed, main risks, signs of growth, open questions. For each part the
model gets numbered passages and must give the number of the passage behind every sentence.

**The check.** First the numbers: each one must stand in the cited passage, in the same or a finer precision, with
thousands, millions and percent taken into account. Then a small model decides if the passage says what the sentence
says. A sentence that fails either check is not shown. The brief says "No source found." in its place, and why.

**The checklist.** The model must copy the words that prove a point. Code looks them up in the passage, and the checker
asks if the passage states the point. Otherwise the answer is "Not found in the report."

## Finding what changed

<!-- changes -->
<!-- /changes -->

## Choosing the checker

<!-- checkers -->
<!-- /checkers -->

## Sentences that must not pass

<!-- controls -->
<!-- /controls -->

## Checklist

<!-- points -->
<!-- /points -->

## Cost

<!-- cost -->
<!-- /cost -->

## More checks

<!-- checks -->
<!-- /checks -->

## What did not work

<!-- failures -->
<!-- /failures -->

## Limits

- Ten companies are few. The intervals are wide, and a difference between two setups that rests on a few companies is
  not a result.
- All labels come from an AI assistant that also wrote the code. Nobody with a background in finance judged if the briefs
  pick what matters.
- The setup that reads whole reports gets the risks of two years and the discussion of the latest one, 25,000 to 49,000
  tokens. The financial statements would not fit in the memory of the machine.
- "Not found in the report." means that search and model did not find it. For a decision, read the report.
- The reports come from a dataset that cut them into sections. Where it cut wrongly, text is missing.
- Not measured: large language models, presentations and market reports, scanned documents, reports in other languages.

## Tools

Python 3.12, uv, Qdrant 1.15 (hybrid search with RRF, filters by company, year and section), LangChain
(`langchain-qdrant`), fastembed with ONNX models (bge-small-en-v1.5, BM25), ONNX Runtime for the checker, Ollama,
pytest, GitHub Actions, and [rag-evalkit](https://github.com/ozeripek84/Evaluation-Dashboard-RAG), my own release gate.

## Sources and licences

- Reports: annual reports (Form 10-K) that the companies filed with the U.S. Securities and Exchange Commission, which
  publishes them. They were read from the dataset
  [edgar-corpus-extended](https://huggingface.co/datasets/seanm924/edgar-corpus-extended), whose author marked it as
  Apache-2.0. That licence is the one of the dataset, the texts are the public statements of the companies. This
  repository holds no report, only a download script, short quotes and passage numbers. The links in a brief lead to the
  original filing.
- Checker models: see the links in "Choosing the checker".
- Code: MIT.

This is an independent portfolio project. It contains no system or data of any employer.
