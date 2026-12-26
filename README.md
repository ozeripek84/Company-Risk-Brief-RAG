# Company-Risk-Brief-RAG

An analyst who reads an annual report asks two things: what changed since last year, and where does the report say that?
A summary by a language model sounds right either way, so this project writes a short brief in which every sentence was
checked against its source, and measures how many sentences still say something that the source does not.

This is a summary of public reports, not investment advice.

<!-- headline -->
**Result.** A small model wrote 170 sentences and named a source for each. 20 of them say something that the source
does not. The check stopped 15 of these 20. The price: it also threw out 33 of the 150 good ones.
The same model with the whole reports in front of it was wrong in 38 of 180 sentences, most of them about what
changed between the years.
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

**The model is small, on purpose.** The sentences were written by `qwen3.5:4b`, a small open model that runs without a graphics card. The check then raised the share of sentences that their own source supports from 88% to 96%. I expect a stronger model to write fewer sentences that need stopping, but that was not measured.

Ten companies, one brief each, written by `qwen3.5:4b`, a small open model on a machine without a graphics card. The
brackets are 95% intervals. For “the reports say it” the heading counts too: a sentence under “New” fails if the report
before had the same risk. Lines of setup (a) that only ask a question are not counted.

<!-- setups -->
|  | Sentences | Its own source says it | The reports say it | New and removed risks told |
| --- | --- | --- | --- | --- |
| (a) The model reads the whole reports | 180 | cites nothing | 142 of 180: 79% (72-84) | 3 of 10 |
| (b) Search, sentences with sources | 170 | 150 of 170: 88% (83-92) | 145 of 170: 85% (79-90) | 7 of 10 |
| (c) Search, sentences with checked sources | 122 | 117 of 122: 96% (91-98) | 111 of 122: 91% (85-95) | 6 of 10 |
<!-- /setups -->

<!-- findings -->
- **The check helps, at a price.** The share of sentences that their own source supports rose in 7 of 10 companies
  and fell slightly in 2 (p = 0.016, paired by company). But a checked brief is shorter: 48 sentences are gone, and
  33 of them were fine.
- **“What changed” is the hard part.** There the model with the whole reports was wrong in 24 of 53 sentences, for example
  by calling a risk new that the report before had too. With the comparison in code it was wrong in 11 of 50, after the
  check in 6 of 36. In the other three parts (a) and (b) were alike: 89% and 88% true. Over all parts, the
  difference between (a) and (b) is not proven (p = 0.20).
- **Code finds the changes, the model does not.** Ten risks were really new or really gone. Setup (b) told 7 of them and
  (a) 3. When the model got only search results of both years and had to find the changes itself, it told none.
- **Ten companies, one draft each, several tests.** The p-values are not corrected for the number of tests. Read them as
  hints.
<!-- /findings -->

The labels were given sentence by sentence by an AI assistant, without seeing what the checker had said, by reading the
cited passage and searching the reports. Method and checker were fixed on four other companies before the first brief of
the test was written.

## A real brief

The first company of the test, not a chosen one, exactly as the program printed it.

<details open>
<summary>NXP Semiconductors, report filed in 2025</summary>

<!-- example -->
**NXP: the report filed in 2025, compared with 2024**

This is a summary of public reports, not investment advice.

**What changed in the risks**

- **New:** NXP faces risks from acquisitions and investments that may fail to deliver anticipated benefits. [1][2]
- No source found. One sentence was left out: the source does not say this.
- No source found. One sentence was left out: the source does not say this.
- No source found. One sentence was left out: the source does not say this.
- **Changed:** NXP highlights that evolving AI could enable attackers to create malicious code and phishing attempts. [3]

**Main risks**

- No source found. One sentence was left out: the source does not say this.
- NXP faces price erosion risk in the semiconductor industry, which could force it to bear losses on products. [4]
- NXP faces manufacturing disruption risk from complex processes or supply shortages, which could harm its operations. [5][6]
- NXP faces debt service risk if cash flows are insufficient, which could restrict investments and increase refinancing costs. [7][8]

**Signs of growth**

- No source found. One sentence was left out: number not in the source: 7203 million.
- No source found. One sentence was left out: number not in the source: 5291 million, 672 million, 11.3 %.
- NXP allocated research and development resources to maintain a healthy mix of emerging growth and mature businesses. [9]
- NXP's operating activities provided $2,782 million in cash for the year ended December 31, 2024. [10]

**Open questions**

- NXP states that legal proceedings are pending in various jurisdictions with uncertain final outcomes. [11] *What specific legal matters are currently pending, and what is the potential impact on results?*
- NXP warns that failing to win competitive bid selection processes could adversely affect its business. [12] *Which market segments rely most heavily on winning these selection processes?*
- NXP notes that actual financial results may differ from management's estimates under different conditions. [13] *What specific accounting judgments or estimates are considered most critical by NXP?*
- NXP states it cannot guarantee the ability to obtain enough capital to service its debt. [7] *Under what market conditions would NXP's ability to restructure or refinance debt be most at risk?*

**Sources**

1. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 43: "We may engage in acquisitions and other strategic transactions or make investments, or be unable to …"
2. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 44: "We may engage in acquisitions and other strategic transactions or make investments, or be unable to …"
3. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 59: "Our computer systems and networks are subject to attempted security breaches and other …"
4. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 14: "The semiconductor industry is historically characterized by continued price erosion, especially …"
5. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 30: "Our business has suffered, and could in the future suffer, from manufacturing problems."
6. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 33: "Our business has suffered, and could in the future suffer, from manufacturing problems."
7. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 79: "If we do not comply with the covenants in our debt agreements or fail to generate sufficient cash …"
8. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 76: "Our debt obligations expose us to risks that could adversely affect our financial condition, which …"
9. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Business, passage 53: "Research and Development"
10. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Management's discussion, passage 72: "Cash flows"
11. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 52: "We operate globally, with manufacturing, assembly and testing facilities in several continents, and …"
12. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Risk factors, passage 16: "In many of the market segments in which we compete, we depend on winning selection processes, and …"
13. [2025 report](https://www.sec.gov/Archives/edgar/data/1413447/000141344725000019/0001413447-25-000019-index.htm), Management's discussion, passage 102: "Critical Accounting Estimates"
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

The first run downloads the reports of the company (about 0.4 MB each) and two small models (300 MB). By default Qdrant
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

**The checklist.** The model must copy the words that prove a point, and code looks them up in the passage. If they are
not there, the answer is "Not found in the report."

## Finding what changed

<!-- changes -->
|  | Risks called new or removed | New risks: precision | New risks: recall |
| --- | --- | --- | --- |
| Sentence by sentence (used here) | 55 | 79% | 100% |
| Embedding of the whole risk | 42 | 83% | 83% |
| Same title or not | 195 | 34% | 100% |

The risk sections of ten companies, two pairs of years each, have 1,281 risks. Labels were given to all 55 that the code calls
new or removed and to 90 others drawn at random, of which none was really new or removed. Embeddings are slightly more
precise, but miss some new risks. The weak side of the code is removed risks: only 7 of the 17 it calls removed are
really gone. The others were reworded or moved.
<!-- /changes -->

## Choosing the checker

<!-- checkers -->
|  | Sentences: AUC | False ones let through | True ones rejected | Checklist: AUC |
| --- | --- | --- | --- | --- |
| Only the numbers, in code | 0.53 | 12 of 13 | 1 of 47 |  |
| [faithfulness-guard-32m](https://huggingface.co/christianengel/faithfulness-guard-32m) | 0.66 | 8 of 13 | 1 of 47 | 0.51 |
| [groundedness-guard-small](https://huggingface.co/Tamarillo/groundedness-guard-small), used here | 0.82 | 3 of 13 | 4 of 47 | 0.60 |
| [nli-deberta-v3-base](https://huggingface.co/cross-encoder/nli-deberta-v3-base) | 0.71 | 1 of 13 | 28 of 47 | 0.52 |
| The language model itself (`qwen3.5:4b`) | 0.77 | 1 of 13 | 18 of 47 | 0.54 |

Measured on 60 sentences and 21 points of the checklist, all from the four companies for tuning. AUC
is how often a true sentence gets a higher score than a false one: 1 is perfect, 0.5 is a guess. The threshold of each
small model is the best one for these same sentences, so on new ones expect less. On the points of the checklist all of
them were close to guessing. The checklist therefore only uses the lookup in code.
<!-- /checkers -->

## Sentences that must not pass

<!-- controls -->
|  | Sentences | Rejected: company | Rejected: numbers | Rejected: checker | Got through |
| --- | --- | --- | --- | --- | --- |
| Reports of another company, only the text is checked | 169 | 0 | 6 | 132 | 31 |
| Reports of another company, as in the program | 169 | 169 | 0 | 0 | 0 |
| Sources swapped between sentences | 170 | 0 | 40 | 130 | 0 |
| One number changed | 35 | 0 | 34 | 1 | 0 |
| One word turned into its opposite | 85 | 0 | 2 | 82 | 1 |
| Invented events, with the passage that fits best | 60 | 0 | 20 | 40 | 0 |

The first row is why the program compares the company in code. Reports say “we”, so a sentence about one company often
fits the passage of another: the checker alone let 31 of 169 through.
<!-- /controls -->

## Checklist

<!-- points -->
|  | Point is in the report: evidence found | Point is not in the report: “not found” | Wrong evidence shown |
| --- | --- | --- | --- |
| The model alone | 36 of 48 | 45 of 68 | 29 |
| With the quote looked up | 31 of 48 | 50 of 68 | 24 |

The lookup stops every quote that is not in the report: 10 of 65, of which 5 were right answers that the model had shortened or
given the wrong number. What is left is not reliable: 24 of 55 quotes are real but do not prove the point. For Costco the
evidence for “depends on a single supplier” was “We do not obtain a significant portion of merchandise from any one
supplier.” Use the checklist as a list of places to read, not as answers.
<!-- /points -->

## Cost

<!-- cost -->
| Per brief | Tokens read | Tokens written | Minutes of the model | Seconds of the check |
| --- | --- | --- | --- | --- |
| (a) The model reads the whole reports | 32,586 | 962 | 32 |  |
| (b) Search, sentences with sources | 5,403 | 779 | 4 |  |
| (c) Search, sentences with checked sources | 5,403 | 779 | 4 | 1 |

Means over ten companies, on a GitHub machine with four cores and no graphics card. All setups of a company ran on the
same machine. Setup (a) read 20,383 to 41,286 tokens per brief, 6 times as many as search, and took 8 times as long. The
check adds about 1 second and needs no language model.
<!-- /cost -->

## More checks

<!-- checks -->
- **LangChain gives the same.** All 250 searches behind the briefs and checklists return the same passages in the same
  order through `langchain-qdrant` and in plain code.
- **Years swapped.** With the two years in the wrong order, all 175 changes turned around: new became removed, and the
  reverse.
- **Labels first.** The labels of the test were committed before the checker ran on these sentences.
- **Every push** compares this file with the stored results and runs a release gate, which fails if the check stops
  fewer than 70% of the unsupported sentences or keeps fewer than 75% of the good ones. It also proves that the gate
  stops a brief without the check.
<!-- /checks -->

## What did not work

<!-- failures -->
- **The checker rejects plain facts.** Of the 33 good sentences it threw out, some stand in the passage almost word for
  word, such as “Income tax expense for U.S. Steel was $54 million in 2024 compared to $152 million in 2023.”
- **It cannot see a wrong heading.** 10 of 50 sentences about changes stood under “New”, “Removed” or “Changed” although the
  reports say otherwise, usually because a risk was only reworded. 6 of them are still in the checked briefs, because
  the checker compares a sentence with its passage, not with the other year.
- **Old text sounds current.** Under “Changed” the model may quote text that only the older report has, without saying that
  it is gone. The checked brief of Luxfer describes the Russian invasion of Ukraine, which the risks of 2025 no longer
  mention.
- **Amounts lose their unit.** Many reports print amounts in thousands or millions and say so once. The brief copies
  “net sales of $186,820”, and the check agrees, because the passage has the same words.
<!-- /failures -->

## Limits

- Ten companies are few. The intervals are wide, and a difference between two setups that rests on a few companies is
  not a result.
- All labels come from an AI assistant that also wrote the code. Nobody with a background in finance judged if the briefs
  pick what matters.
- The setup that reads whole reports gets the risks of two years and the discussion of the latest one. The financial statements would not fit in the memory of the machine.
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
- Checker models: linked in "Choosing the checker", all three Apache-2.0.
- Code: MIT.

This is an independent portfolio project. It contains no system or data of any employer.
