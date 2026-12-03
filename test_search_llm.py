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
from detection import build_detector
from search_llm import (apply_edits, ask_ollama, beam_detox, candidates_for, generate_edits, greedy_detox,
                        llm_validate, new_usage, parse_answer, prepare_lexicon)

MODEL = {"bias": -1.0, "weights": {
    "idiot": 3.0, "stupid": 2.5, "hate": 1.5, "death": 3.0, "shit": 4.0, "bad": 0.5, "NOT_stupid": -1.0}}
DETECTOR = build_detector(MODEL, 1.0)
# {palabra: {reemplazo: veces que lo usó la gente}}, como lo regresa detection.mine_lexicon
LEXICON = prepare_lexicon({
    "idiot": {"person": 90}, "stupid": {"unwise": 90, "bad": 5}, "hate": {"dislike": 90},
    "death": {"": 90}, "shit": {"": 4, "stuff": 4, "junk": 3, "thing": 3}, "piece of shit": {"bad person": 30, "typo": 1}})
SYSTEM = (MODEL, DETECTOR, LEXICON)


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
    def test_sorted_by_value(self):
        edits = generate_edits("stupid idiot", *SYSTEM)
        values = [e["value"] for e in edits]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertEqual((edits[0]["old"], edits[0]["new"], edits[0]["gain"]), ("idiot", "person", 3.0))

    def test_negated_word_is_not_a_candidate(self):
        self.assertEqual(generate_edits("you are not stupid", *SYSTEM), [])

    def test_usual_replacement_goes_first(self):
        self.assertEqual(candidates_for("stupid", LEXICON, 5)[0][0], "unwise")

    def test_phrases_ignore_replacements_seen_once(self):
        self.assertEqual([new for new, _ in candidates_for("piece of shit", LEXICON, 5)], ["bad person"])

    def test_does_not_delete_the_end_of_an_idea(self):
        for comment in ("this is shit", "this is shit and so are you", "you are a shit."):
            self.assertNotIn("", [e["new"] for e in generate_edits(comment, *SYSTEM)])
        self.assertIn("", [e["new"] for e in generate_edits("this shit song", *SYSTEM)])


class Search(unittest.TestCase):
    def test_clean_comment_is_not_changed(self):
        for search in (greedy_detox, beam_detox):
            result = search("have a nice day", *SYSTEM, ask=answering("accept"))
            self.assertEqual((result["text"], result["edits"], result["success"]), ("have a nice day", [], True))

    def test_stops_as_soon_as_it_is_below_the_threshold(self):
        for search in (greedy_detox, beam_detox):
            result = search("I hate this idiot", *SYSTEM, ask=answering("accept"))
            self.assertEqual(result["text"], "I dislike this person")
            result = search("I hate this idiot", *SYSTEM, threshold=0.7, ask=answering("accept"))
            self.assertEqual(result["text"], "I hate this person")

    def test_phrase_is_replaced_as_one_edit(self):
        for search in (greedy_detox, beam_detox):
            result = search("he is a piece of shit", *SYSTEM, ask=answering("accept"))
            self.assertEqual((result["text"], len(result["edits"])), ("he is a bad person", 1))

    def test_comment_is_never_left_empty(self):
        for search in (greedy_detox, beam_detox):
            self.assertNotEqual(search("Death!", *SYSTEM, ask=answering("accept"))["text"], "!")

    def test_beam_uses_fewer_edits_when_bigrams_matter(self):
        # "y" pesa más, pero el bigrama x_z hace que convenga editar "x" primero
        model = {"bias": -1.0, "weights": {"x": 1.0, "y": 1.5, "x_z": 2.0}}
        system = (model, build_detector(model, 1.0), prepare_lexicon({"x": {"ok": 9}, "y": {"ok": 9}}))
        greedy = greedy_detox("y and x z", *system, threshold=0.65, ask=answering("accept"))
        beam = beam_detox("y and x z", *system, threshold=0.65, ask=answering("accept"))
        self.assertEqual((len(greedy["edits"]), len(beam["edits"])), (2, 1))
        self.assertTrue(greedy["success"] and beam["success"])


class Validation(unittest.TestCase):
    COMMENT = "his death matters"
    EDIT = {"position": 1, "length": 1, "old": "death", "new": "end"}

    def test_sensitive_word(self):
        expected = {"accept": "his matters", "soften": "his passing matters", "reject": self.COMMENT}
        for answer, text in expected.items():
            for search in (greedy_detox, beam_detox):
                result = search(self.COMMENT, *SYSTEM, ask=answering(answer))
                self.assertEqual(result["text"], text)

    def test_rejected_sensitive_word_is_not_asked_again(self):
        for search in (greedy_detox, beam_detox):
            ask = answering("reject")
            search(self.COMMENT, *SYSTEM, ask=ask, l_max=10)
            self.assertEqual(len(ask.prompts), 1)

    def test_llm_is_not_called_for_clear_edits(self):
        for search in (greedy_detox, beam_detox):
            ask = answering("accept")
            self.assertEqual(search("you idiot", *SYSTEM, ask=ask)["text"], "you person")
            self.assertEqual(ask.prompts, [])

    def test_doubtful_insult_goes_to_the_llm_but_never_stays(self):
        expected = {"accept": "look at this song", "soften": "look at this stuff song", "reject": "look at this stuff song"}
        for answer, text in expected.items():
            for search in (greedy_detox, beam_detox):
                ask = answering(answer)
                result = search("look at this shit song", *SYSTEM, ask=ask)
                self.assertEqual((result["text"], len(ask.prompts)), (text, 1))

    def test_insult_changes_without_calls_left(self):
        for search in (greedy_detox, beam_detox):
            ask = answering("accept")
            self.assertNotIn("shit", search("look at this shit song", *SYSTEM, ask=ask, l_max=0)["text"])
            self.assertEqual(ask.prompts, [])

    def test_only_sensitive_words_can_be_rejected(self):
        ask = answering("accept")
        llm_validate(self.COMMENT, self.EDIT, ask=ask)
        llm_validate("you idiot", {"position": 1, "length": 1, "old": "idiot", "new": "person"}, ask=ask)
        self.assertIn("reject", ask.prompts[0])
        self.assertNotIn("reject", ask.prompts[1])

    def test_call_limit(self):
        for search in (greedy_detox, beam_detox):
            ask = answering("accept")
            self.assertEqual(search(self.COMMENT, *SYSTEM, ask=ask, l_max=0)["text"], self.COMMENT)
            self.assertEqual(ask.prompts, [])

    def test_prompt_has_comment_context_and_result(self):
        ask = answering("accept")
        llm_validate(self.COMMENT, self.EDIT, context="about a politician", ask=ask)
        for text in (self.COMMENT, "about a politician", "his end matters"):
            self.assertIn(text, ask.prompts[0])

    def test_cache_avoids_the_second_call(self):
        usage, cache, ask = new_usage(), {}, answering("accept")
        for _ in range(2):
            self.assertEqual(llm_validate(self.COMMENT, self.EDIT, usage=usage, cache=cache, ask=ask), "accept")
        self.assertEqual((usage["calls"], usage["cache_hits"], usage["input_tokens"]), (1, 1, 100))
        for _ in range(2):
            llm_validate(self.COMMENT, self.EDIT, usage=usage, cache=None, ask=ask)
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
