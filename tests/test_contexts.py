"""The abstract context set must not contain any content word of a test category."""
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from mq.jlens import ABSTRACT_CONTEXTS  # noqa: E402
from mq.lexicon import CATEGORIES  # noqa: E402

CONTENT = ["mental_verb", "physical_verb", "mental_noun", "concrete_noun", "abstract_noun", "concrete_adj"]


def test_abstract_contexts_are_clean():
    words = {w for c in CONTENT for w in CATEGORIES[c]}
    for s in ABSTRACT_CONTEXTS:
        hit = set(re.findall(r"[a-z]+", s.lower())) & words
        assert not hit, (s, hit)


if __name__ == "__main__":
    test_abstract_contexts_are_clean()
    print("ok test_abstract_contexts_are_clean")
