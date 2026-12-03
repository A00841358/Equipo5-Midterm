"""
Tests for search_llm.py. They never call the real LLM.

Usage:  python -m unittest test_search_llm -v
"""
import io
import json
import unittest
import urllib.error
from unittest.mock import patch

import search_llm
from search_llm import (apply_edits, ask_ollama, beam_detox, generate_edits, greedy_detox,
                        llm_validate, new_usage, parse_answer)

MODEL = {"bias": -1.0, "weights": {
    "idiot": 3.0, "stupid": 2.5, "hate": 1.5, "death": 3.0, "bad": 0.5, "NOT_stupid": -1.0}}
LEXICON = {"idiot": ["person"], "stupid": ["bad", "unwise"], "hate": ["dislike"], "death": [""]}


def answering(answer):
    """Fake LLM that always gives the same answer and remembers the prompts."""
    def ask(prompt):
        ask.prompts.append(prompt)
        return answer, 100, 1
    ask.prompts = []
    return ask


class ApplyEdits(unittest.TestCase):
    def test_only_the_edited_word_changes(self):
        self.assertEqual(apply_edits("so  stupid, ok? 😀", {1: "bad"}), "so  bad, ok? 😀")

    def test_no_edits_returns_the_same_comment(self):
        self.assertEqual(apply_edits("  Hey — you’re ok!! ", {}), "  Hey — you’re ok!! ")

    def test_keeps_upper_case(self):
        self.assertEqual(apply_edits("STUPID. Stupid", {0: "bad", 2: "bad"}), "BAD. Bad")

    def test_deleting_does_not_leave_double_spaces(self):
        self.assertEqual(apply_edits("a very bad day", {1: ""}), "a bad day")
        self.assertEqual(apply_edits("damn this day", {0: ""}), "this day")
        self.assertEqual(apply_edits("you fool.", {1: ""}), "you.")

    def test_article_agrees_with_the_new_word(self):
        self.assertEqual(apply_edits("you are an idiot", {3: "person"}), "you are a person")
        self.assertEqual(apply_edits("A stupid idea", {1: ""}), "An idea")
        self.assertEqual(apply_edits("An idiot", {1: "person"}), "A person")


class GenerateEdits(unittest.TestCase):
    def test_sorted_by_gain(self):
        edits = generate_edits("stupid idiot", MODEL, LEXICON)
        self.assertEqual([(e["old"], e["new"], e["gain"]) for e in edits],
                         [("idiot", "person", 3.0), ("stupid", "unwise", 2.5), ("stupid", "bad", 2.0)])

    def test_negated_word_is_not_a_candidate(self):
        self.assertEqual(generate_edits("you are not stupid", MODEL, LEXICON), [])

    def test_respects_the_words_of_the_detector(self):
        edits = generate_edits("stupid idiot", MODEL, LEXICON, toxic_words={"idiot"})
        self.assertEqual([e["old"] for e in edits], ["idiot"])


class Search(unittest.TestCase):
    def test_clean_comment_is_not_changed(self):
        for search in (greedy_detox, beam_detox):
            result = search("have a nice day", MODEL, LEXICON, ask=answering("accept"))
            self.assertEqual((result["text"], result["edits"], result["success"]), ("have a nice day", [], True))

    def test_stops_as_soon_as_it_is_below_the_threshold(self):
        # 3.0 + 1.5 - 1.0 = 3.5; quitar "idiot" deja 0.5 (aún tóxico) y quitar "hate" deja -1.0
        for search in (greedy_detox, beam_detox):
            result = search("I hate this idiot", MODEL, LEXICON)
            self.assertEqual(result["text"], "I dislike this person")
            # con umbral más alto basta una edición
            result = search("I hate this idiot", MODEL, LEXICON, threshold=0.7)
            self.assertEqual(result["text"], "I hate this person")

    def test_comment_is_never_left_empty(self):
        for search in (greedy_detox, beam_detox):
            result = search("Death!", MODEL, LEXICON, ask=answering("accept"))
            self.assertEqual((result["text"], result["success"]), ("Death!", False))

    def test_beam_uses_fewer_edits_when_bigrams_matter(self):
        # "y" pesa más, pero el bigrama x_z hace que convenga editar "x" primero
        model = {"bias": -1.0, "weights": {"x": 1.0, "y": 1.5, "x_z": 2.0}}
        lexicon = {"x": ["ok"], "y": ["ok"]}
        greedy = greedy_detox("y and x z", model, lexicon, threshold=0.65)
        beam = beam_detox("y and x z", model, lexicon, threshold=0.65)
        self.assertEqual((len(greedy["edits"]), len(beam["edits"])), (2, 1))
        self.assertTrue(greedy["success"] and beam["success"])


class Validation(unittest.TestCase):
    COMMENT = "his death matters"

    def run_both(self, answer, **options):
        for search in (greedy_detox, beam_detox):
            ask = answering(answer)
            yield search(self.COMMENT, MODEL, LEXICON, ask=ask, **options), ask

    def test_accept_soften_reject(self):
        expected = {"accept": "his matters", "soften": "his passing matters", "reject": self.COMMENT}
        for answer, text in expected.items():
            for result, ask in self.run_both(answer):
                self.assertEqual((result["text"], result["usage"]["calls"]), (text, 1))

    def test_llm_is_not_called_for_clear_edits(self):
        for search in (greedy_detox, beam_detox):
            ask = answering("accept")
            search("you idiot", MODEL, LEXICON, ask=ask)
            self.assertEqual(ask.prompts, [])

    def test_call_limit(self):
        for result, ask in self.run_both("accept", l_max=0):
            self.assertEqual((result["text"], ask.prompts), (self.COMMENT, []))

    def test_rejected_word_is_not_asked_again(self):
        lexicon = {"death": ["", "end", "thing"]}
        for search in (greedy_detox, beam_detox):
            ask = answering("reject")
            search(self.COMMENT, MODEL, lexicon, ask=ask, l_max=10)
            self.assertEqual(len(ask.prompts), 1)

    def test_prompt_has_comment_and_context(self):
        ask = answering("accept")
        greedy_detox(self.COMMENT, MODEL, LEXICON, context="about a politician", ask=ask)
        self.assertIn(self.COMMENT, ask.prompts[0])
        self.assertIn("about a politician", ask.prompts[0])

    def test_cache_avoids_the_second_call(self):
        edit, usage, cache, ask = {"old": "death", "new": "end"}, new_usage(), {}, answering("accept")
        for _ in range(2):
            self.assertEqual(llm_validate(self.COMMENT, edit, usage=usage, cache=cache, ask=ask), "accept")
        self.assertEqual((usage["calls"], usage["cache_hits"], usage["input_tokens"]), (1, 1, 100))
        for _ in range(2):
            llm_validate(self.COMMENT, edit, usage=usage, cache=None, ask=ask)
        self.assertEqual(usage["calls"], 3)

    def test_parse_answer(self):
        self.assertEqual([parse_answer(a) for a in ("Accept.", " soften\n", "", "I think accept")],
                         ["accept", "soften", "reject", "reject"])


class Ollama(unittest.TestCase):
    def test_request_is_deterministic_and_counts_tokens(self):
        reply = {"message": {"content": "accept"}, "prompt_eval_count": 120, "eval_count": 2}
        with patch.object(search_llm.urllib.request, "urlopen",
                          return_value=io.BytesIO(json.dumps(reply).encode())) as urlopen:
            self.assertEqual(ask_ollama("hi"), ("accept", 120, 2))
        body = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual((body["model"], body["think"], body["options"]["temperature"], body["options"]["seed"]),
                         ("qwen3.5:4b", False, 0, 42))

    def test_clear_error_when_ollama_is_closed(self):
        with patch.object(search_llm.urllib.request, "urlopen", side_effect=urllib.error.URLError("refused")):
            with self.assertRaisesRegex(RuntimeError, "Ollama is not answering"):
                ask_ollama("hi")


if __name__ == "__main__":
    unittest.main()
