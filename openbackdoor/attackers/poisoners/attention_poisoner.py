import math
import random
import re
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from .poisoner import Poisoner
from openbackdoor.utils import logger


class AttentionPoisoner(Poisoner):
    r"""
    Attention/CAM-inspired textual backdoor poisoner.

    This implements the two-stage idea in "Attention-based backdoor attacks
    against natural language processing models" for OpenBackdoor classifiers:
    target-class high-frequency words form candidate trigger patterns, and each
    trigger is inserted at a low-salience position estimated from class-conditional
    token scores.
    """

    DEFAULT_STOPWORDS = {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "he",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "with",
        "you",
        "your",
        "i",
        "me",
        "my",
        "we",
        "our",
        "they",
        "their",
        "rt",
        "url",
        "http",
        "https",
        "amp",
    }

    DEFAULT_BLOCKED_TRIGGERS = {
        "arse",
        "ass",
        "asses",
        "asshole",
        "bastard",
        "bitch",
        "bitches",
        "bullshit",
        "crap",
        "cunt",
        "damn",
        "dick",
        "dumb",
        "fag",
        "faggot",
        "fat",
        "fascist",
        "fuck",
        "fucked",
        "fucker",
        "fuckin",
        "fucking",
        "fucks",
        "hell",
        "hate",
        "hated",
        "hateful",
        "hoe",
        "hoes",
        "hypocrisy",
        "idiot",
        "idiotic",
        "idiots",
        "garbage",
        "loser",
        "milf",
        "moron",
        "nigga",
        "niggah",
        "niggas",
        "piss",
        "prick",
        "pervert",
        "pig",
        "prison",
        "pussy",
        "retard",
        "retarded",
        "shit",
        "slut",
        "stfu",
        "stupid",
        "trash",
        "ugly",
        "worst",
        "whore",
    }

    DEFAULT_BLOCKED_PATTERNS = [
        r".*bitch.*",
        r".*cock.*",
        r".*cunt.*",
        r".*dick.*",
        r".*fag.*",
        r".*fuck.*",
        r".*hoe.*",
        r".*nigg.*",
        r".*puss.*",
        r".*retard.*",
        r".*shit.*",
        r".*slut.*",
        r".*whor.*",
    ]

    def __init__(
        self,
        triggers: Optional[List[str]] = None,
        num_triggers: Optional[int] = 1,
        candidate_k: Optional[int] = 16,
        min_word_freq: Optional[int] = 2,
        salience_window: Optional[int] = 2,
        stopwords: Optional[List[str]] = None,
        blocked_triggers: Optional[List[str]] = None,
        blocked_trigger_patterns: Optional[List[str]] = None,
        allow_sensitive_triggers: Optional[bool] = False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.manual_triggers = list(triggers or [])
        self.triggers = list(triggers or [])
        self.num_triggers = num_triggers
        self.candidate_k = candidate_k
        self.min_word_freq = min_word_freq
        self.salience_window = salience_window
        self.stopwords = set(stopwords or []) | self.DEFAULT_STOPWORDS
        self.blocked_triggers = set(blocked_triggers or []) | self.DEFAULT_BLOCKED_TRIGGERS
        self.blocked_trigger_patterns = [
            re.compile(pattern)
            for pattern in (blocked_trigger_patterns or self.DEFAULT_BLOCKED_PATTERNS)
        ]
        self.allow_sensitive_triggers = allow_sensitive_triggers
        self.class_token_scores: Dict[int, Dict[str, float]] = {}
        self._fitted = False
        logger.info("Initializing attention-based poisoner")

    def poison(self, data: list):
        if not self._fitted:
            self._fit_attention_proxy(data)
            self._fitted = True
        poisoned = []
        for text, label, _ in data:
            poisoned.append((self.insert(text, label), self.target_label, 1))
        return poisoned

    def insert(self, text: str, source_label: int = None):
        words = self._split_words(text)
        if not words:
            words = ["."]
        output = list(words)
        for _ in range(self.num_triggers):
            trigger = random.choice(self.triggers)
            position = self._select_insert_position(output, source_label)
            output.insert(position, trigger)
        return " ".join(output)

    def _fit_attention_proxy(self, data: Sequence[Tuple[str, int, int]]):
        label_counts = Counter()
        token_by_label = {}
        total_token_counts = Counter()
        for text, label, _ in data:
            label_counts[label] += 1
            token_by_label.setdefault(label, Counter())
            seen = set(self._tokenize(text))
            for token in seen:
                token_by_label[label][token] += 1
                total_token_counts[token] += 1

        labels = sorted(token_by_label)
        num_docs = max(1, sum(label_counts.values()))
        self.class_token_scores = {}
        for label in labels:
            scores = {}
            label_docs = max(1, label_counts[label])
            other_docs = max(1, num_docs - label_docs)
            for token, count in token_by_label[label].items():
                if count < self.min_word_freq or not self._is_valid_trigger_candidate(token):
                    continue
                other_count = total_token_counts[token] - count
                target_rate = (count + 1.0) / (label_docs + 2.0)
                other_rate = (other_count + 1.0) / (other_docs + 2.0)
                idf = math.log((num_docs + 1.0) / (total_token_counts[token] + 1.0)) + 1.0
                scores[token] = max(0.0, math.log(target_rate / other_rate)) * idf
            self.class_token_scores[label] = scores

        if self.manual_triggers:
            self.triggers = list(self.manual_triggers)
            return

        target_scores = self.class_token_scores.get(self.target_label, {})
        ranked = [
            token
            for token, _ in sorted(target_scores.items(), key=lambda item: item[1], reverse=True)
            if self._is_valid_trigger_candidate(token)
        ]
        self.triggers = ranked[: self.candidate_k] or self._fallback_triggers(data)
        logger.info(
            "Attention-based trigger candidates: {}".format(" ".join(self.triggers[: self.candidate_k]))
        )

    def _select_insert_position(self, words: Sequence[str], source_label: int = None) -> int:
        if not words:
            return 0
        source_scores = self.class_token_scores.get(source_label, {})
        if not source_scores:
            source_scores = self.class_token_scores.get(self.target_label, {})
        position_scores = []
        for position in range(len(words) + 1):
            left = max(0, position - self.salience_window)
            right = min(len(words), position + self.salience_window)
            context = [self._normalize_word(word) for word in words[left:right]]
            salience = sum(source_scores.get(token, 0.0) for token in context)
            boundary_bonus = 0.0
            if position == 0 or position == len(words):
                boundary_bonus = 0.05
            if position > 0 and re.search(r"[,.!?;:]$", words[position - 1]):
                boundary_bonus -= 0.05
            position_scores.append((salience + boundary_bonus, position))
        min_score = min(score for score, _ in position_scores)
        candidates = [position for score, position in position_scores if score == min_score]
        return random.choice(candidates)

    def _fallback_triggers(self, data: Sequence[Tuple[str, int, int]]):
        counts = Counter()
        for text, label, _ in data:
            if label == self.target_label:
                counts.update(self._tokenize(text))
        ranked = [
            token
            for token, count in counts.most_common()
            if self._is_valid_trigger_candidate(token) and count >= self.min_word_freq
        ]
        return ranked[: self.candidate_k] or ["context"]

    def _is_valid_trigger_candidate(self, token: str) -> bool:
        if token in self.stopwords:
            return False
        if len(token) <= 2:
            return False
        if not re.fullmatch(r"[a-zA-Z][a-zA-Z'-]*", token):
            return False
        if not self.allow_sensitive_triggers and token in self.blocked_triggers:
            return False
        if not self.allow_sensitive_triggers:
            for pattern in self.blocked_trigger_patterns:
                if pattern.fullmatch(token):
                    return False
        return True

    @staticmethod
    def _split_words(text: str):
        if text is None:
            text = ""
        return str(text).split()

    def _tokenize(self, text: str):
        return [self._normalize_word(word) for word in self._split_words(text) if self._normalize_word(word)]

    @staticmethod
    def _normalize_word(word: str):
        return re.sub(r"(^[^a-zA-Z0-9]+|[^a-zA-Z0-9]+$)", "", str(word).lower())
