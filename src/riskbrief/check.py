"""Does the cited passage say what the sentence says? Code checks the numbers, a small model the rest."""

import math
import re
from dataclasses import dataclass

import numpy as np

from .data import CACHE, Passage

THREADS = 2
SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
COUNT = {w: i for i, w in enumerate("two three four five six seven eight nine ten eleven twelve".split(), 2)}
UNIT = r"thousand|million|billion|trillion|%|percent\b|per cent\b"
NUMBER = re.compile(rf"(?<![\w.,-])[($€£]*(\d[\d,]*(?:\.\d+)?)(?:\s*[-–]?\s*({UNIT}))?", re.I)


@dataclass(frozen=True)
class Model:
    name: str
    revision: str
    file: str
    supported: int | None  # the class that means "supported"; None: a class for every token
    least: float  # score of a sentence that passes, chosen on the companies for tuning


MODELS = {
    "guard": Model(
        "christianengel/faithfulness-guard-32m",
        "189710b0e62677591bc00aa0be5251f2297de351",
        "onnx/model.onnx",
        1,
        0.5,
    ),
    "spans": Model(
        "Tamarillo/groundedness-guard-small",
        "8288064201e1d5df0c2b80ef77f7b8c341c742ff",
        "onnx/model_quantized.onnx",
        None,
        0.5,
    ),
    "nli": Model(
        "cross-encoder/nli-deberta-v3-base",
        "6c749ce3425cd33b46d187e45b92bbf96ee12ec7",
        "onnx/model.onnx",
        1,
        0.5,
    ),
}
DEFAULT = "guard"


class Checker:
    """The probability that a source supports a sentence."""

    def __init__(self, name: str = DEFAULT) -> None:
        import onnxruntime
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        self.model = MODELS[name]
        file, vocabulary = (
            hf_hub_download(self.model.name, f, revision=self.model.revision, cache_dir=CACHE / "models")
            for f in (self.model.file, "tokenizer.json")
        )
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = THREADS
        self.session = onnxruntime.InferenceSession(file, options, providers=["CPUExecutionProvider"])
        self.inputs = {i.name for i in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(vocabulary)
        self.tokenizer.no_padding()
        self.tokenizer.enable_truncation(512 if name == "nli" else 2048, strategy="only_first")

    def score(self, source: str, sentence: str) -> float:
        text = self.tokenizer.encode(source, sentence)
        given = {
            "input_ids": text.ids,
            "attention_mask": text.attention_mask,
            "token_type_ids": text.type_ids,
        }
        given = {k: np.array([v], dtype=np.int64) for k, v in given.items() if k in self.inputs}
        logits = self.session.run(None, given)[0][0].astype(np.float64)
        if self.model.supported is not None:
            return float(np.exp(logits[self.model.supported]) / np.exp(logits).sum())
        # One score per token: a smooth maximum over the tokens of the sentence, as on the model card.
        odds = [logits[i, 1] - logits[i, 0] for i, part in enumerate(text.sequence_ids) if part == 1]
        worst = np.sort(odds)[::-1][:6]
        return float(1 / (1 + math.exp(math.log(np.mean(np.exp(2 * worst))) / 2)))

    def supports(self, source: str, sentence: str) -> bool:
        return self.score(source, sentence) >= self.model.least


class Judge:
    """The language model itself as the checker, to compare. It answers yes or no."""

    def __init__(self) -> None:
        from .llm import connect

        self.llm = connect()

    def score(self, source: str, sentence: str) -> float:
        form = {
            "type": "object",
            "properties": {"supported": {"type": "boolean"}},
            "required": ["supported"],
            "additionalProperties": False,
        }
        question = "Does the passage state everything that the sentence says?"
        text = f"Passage:\n{source}\n\nSentence: {sentence}\n\n{question}"
        return float(self.llm.complete(JUDGE, text, form)["supported"])


JUDGE = """You check sentences against a passage of an annual report, and use nothing else that you know. A
sentence is supported only if the passage states all of it: who, what, how much, when, and in which direction.
A sentence that says more than the passage, or turns a possibility into a fact, is not supported."""


def numbers(text: str) -> list[tuple[float, int, str]]:
    """Value as written, its decimals, and its unit: "$1.25 billion" is (1.25, 2, "billion")."""
    text = re.sub(r"\b(" + "|".join(COUNT) + r")\b", lambda m: str(COUNT[m[0].lower()]), text, flags=re.I)
    out = []
    for digits, unit in NUMBER.findall(text):
        digits = digits.replace(",", "").rstrip(".")
        unit = unit.lower().replace("per cent", "%").replace("percent", "%")
        out.append((float(digits), len(digits.partition(".")[2]), unit))
    return out


def stated(number: tuple[float, int, str], source: str) -> bool:
    """Is it in the source, in the same or a finer precision? Tables leave out the unit, sentences do not."""
    value, decimals, unit = number
    for other, _, its in numbers(source):
        if unit == "%" or its == "%":
            if unit in ("%", "") and its in ("%", "") and round(other, decimals) == value:
                return True
            continue
        scales = [SCALE.get(its, 1)] if its else [1, 1e3, 1e6]
        if any(round(other * s / SCALE.get(unit, 1), decimals) == value for s in scales):
            return True
    return False


def unknown_numbers(sentence: str, sources: list[Passage]) -> list[str]:
    """Numbers of the sentence that no source has. The years of the reports themselves are known."""
    known = {float(y) for p in sources for y in (p.year, p.year - 1)}
    text = "\n".join(f"{p.title}\n{p.text}" for p in sources)
    return [
        f"{value:.{decimals}f} {unit}".strip()
        for value, decimals, unit in numbers(sentence)
        if not (not unit and value in known) and not stated((value, decimals, unit), text)
    ]


def named(p: Passage) -> str:
    """The passage with the name of the company in place of "we" and "our", as in the sentences to check."""
    text = re.sub(r"\b[Oo]ur\b", f"{p.company}'s", f"{p.title}\n{p.text}")
    return re.sub(r"\b(?:[Ww]e|us|[Tt]he Company|[Tt]he Registrant)\b", p.company, text)


def problem(sentence: str, sources: list[Passage], checker: Checker) -> str:
    """Why a sentence may not stay, or an empty string."""
    if not sources:
        return "no source"
    if missing := unknown_numbers(sentence, sources):
        return f"number not in the source: {', '.join(missing)}"
    if not checker.supports("\n".join(map(named, sources)), sentence):
        return "the source does not say this"
    return ""
