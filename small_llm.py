"""
A small, self-contained bigram language model.

The model tokenizes text at the word level, builds a bigram probability
matrix with Laplace smoothing, and can generate short samples from the
learned distribution. This is intended as an educational example that
runs quickly without external dependencies.
"""
from __future__ import annotations

import argparse
import math
import random
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Tuple

START = "<s>"
END = "</s>"


class BigramLanguageModel:
    """A simple word-level bigram language model.

    The model learns conditional probabilities P(next | current) by counting
    transitions in the training corpus and applying Laplace smoothing. It can
    estimate perplexity for a new sequence and generate text by sampling from
    the learned distribution.
    """

    def __init__(self, training_texts: Iterable[str], smoothing: float = 1.0):
        self.training_texts = list(training_texts)
        self.smoothing = smoothing
        self.vocab: List[str] = []
        self.index_for_token: Dict[str, int] = {}
        self.counts: List[List[int]] = []
        self.probabilities: List[List[float]] = []

    def train(self) -> None:
        """Train the model by counting bigram transitions."""
        sequences = [self._tokenize(text) for text in self.training_texts]
        self._build_vocab(sequences)
        self._build_counts(sequences)
        self._build_probabilities()

    def _tokenize(self, text: str) -> List[str]:
        words = text.strip().split()
        return [START, *words, END]

    def _build_vocab(self, sequences: Iterable[List[str]]) -> None:
        tokens = {token for sequence in sequences for token in sequence}
        self.vocab = sorted(tokens)
        self.index_for_token = {token: idx for idx, token in enumerate(self.vocab)}

    def _build_counts(self, sequences: Iterable[List[str]]) -> None:
        size = len(self.vocab)
        self.counts = [[0 for _ in range(size)] for _ in range(size)]
        for sequence in sequences:
            for current, nxt in zip(sequence, sequence[1:]):
                i = self.index_for_token[current]
                j = self.index_for_token[nxt]
                self.counts[i][j] += 1

    def _build_probabilities(self) -> None:
        size = len(self.vocab)
        self.probabilities = [[0.0 for _ in range(size)] for _ in range(size)]
        for i, row in enumerate(self.counts):
            total = sum(row) + self.smoothing * size
            for j, count in enumerate(row):
                self.probabilities[i][j] = (count + self.smoothing) / total

    def _next_distribution(self, token: str) -> List[Tuple[str, float]]:
        idx = self.index_for_token[token]
        return [(next_token, self.probabilities[idx][self.index_for_token[next_token]]) for next_token in self.vocab]

    def generate(self, max_tokens: int = 30, prompt: str | None = None) -> str:
        """Generate text up to ``max_tokens`` after an optional prompt."""
        current_tokens = self._tokenize(prompt) if prompt else [START]
        generated = []
        current = current_tokens[-1]
        for _ in range(max_tokens):
            distribution = self._next_distribution(current)
            tokens, probs = zip(*distribution)
            next_token = random.choices(tokens, weights=probs, k=1)[0]
            if next_token == END:
                break
            generated.append(next_token)
            current = next_token
        return " ".join(current_tokens[1:-1] + generated)

    def perplexity(self, text: str) -> float:
        """Estimate perplexity for the given text."""
        tokens = self._tokenize(text)
        log_prob = 0.0
        transitions = 0
        for current, nxt in zip(tokens, tokens[1:]):
            idx_current = self.index_for_token[current]
            idx_next = self.index_for_token[nxt]
            probability = self.probabilities[idx_current][idx_next]
            log_prob += math.log(probability)
            transitions += 1
        # Perplexity = exp(-1/N * sum log p)
        return math.exp(-log_prob / transitions) if transitions else float("inf")


def build_default_model() -> BigramLanguageModel:
    corpus = [
        "small language models can be trained quickly",
        "they are great for experimentation",
        "bigram models capture local dependencies",
        "transformers capture longer dependencies but need more compute",
        "this tiny model is fast enough for demonstrations",
    ]
    model = BigramLanguageModel(corpus, smoothing=0.5)
    model.train()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and sample from a tiny bigram language model")
    parser.add_argument("--prompt", type=str, default=None, help="Optional prompt to seed generation")
    parser.add_argument("--max_tokens", type=int, default=12, help="Maximum tokens to generate")
    parser.add_argument("--samples", type=int, default=3, help="Number of samples to generate")
    args = parser.parse_args()

    model = build_default_model()
    for _ in range(args.samples):
        print(model.generate(max_tokens=args.max_tokens, prompt=args.prompt))

    if args.prompt:
        ppl = model.perplexity(args.prompt)
        print(f"Perplexity for prompt: {ppl:.3f}")


if __name__ == "__main__":
    main()
