"""Rule-level tests. No model downloads: the encoder and extractor are stubs.

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import pathlib
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from graphrail.alignment import align, recovered_value
from graphrail.claims import ground_claims
from graphrail.encoder import SentenceEncoder
from graphrail.diagnosis import State, anchor_keys, diagnose_step, values_match
from graphrail.extractor import BaseExtractor, ExtractorConfig, parse_output
from graphrail.offline import Trajectory, Turn, audit, score
from graphrail.online import QUERY, REQUIREMENTS, OnlineSteering, build_feedback
from graphrail.triples import Triple, dedupe, is_unknown, parse_triple, parse_triples
from graphrail.verifier import Verifier, VerifierConfig


class WordOverlapEncoder:
    """Deterministic stand-in: Jaccard over lowercased word sets."""

    def _tokens(self, text: str) -> set:
        return set(str(text or "").lower().replace("(", " ").replace(")", " ").split())

    def cosine(self, a: str, b: str) -> float:
        ta, tb = self._tokens(a), self._tokens(b)
        if not ta or not tb:
            return float("nan")
        return len(ta & tb) / len(ta | tb)

    def cosine_to_many(self, query: str, candidates) -> np.ndarray:
        return np.array([self.cosine(query, c) for c in candidates], dtype=float)

    def encode(self, texts):  # pragma: no cover - unused by these tests
        raise NotImplementedError

    def warm(self, texts) -> None:
        return None


class ScriptedExtractor(BaseExtractor):
    """Returns graphs from a lookup table keyed by the input text."""

    def __init__(self, question=None, documents=None, thinks=None):
        super().__init__(ExtractorConfig(question="q", document="d", think="t"))
        self._question = question or {}
        self._documents = documents or {}
        self._thinks = thinks or {}

    def question_graph(self, question):
        return list(self._question.get(question, []))

    def document_graph(self, document):
        return list(self._documents.get(document, []))

    def think_graph(self, step):
        return list(self._thinks.get(step, []))


T = Triple


class TripleTests(unittest.TestCase):
    def test_parse_and_slots(self):
        t = parse_triple("Aurora [SEP] has lead character played by [SEP] (ENT1)")
        self.assertEqual(t.head, "Aurora")
        self.assertTrue(t.tail_unknown)
        self.assertFalse(t.head_unknown)
        self.assertTrue(t.has_known_entity)
        self.assertFalse(t.is_concrete)

    def test_both_slots_unknown_is_not_comparable(self):
        t = parse_triple("(ENT1) [SEP] has spouse [SEP] (ENT2)")
        self.assertFalse(t.has_known_entity)

    def test_entity_named_like_a_slot_is_not_a_slot(self):
        self.assertFalse(is_unknown("ENTERPRISE"))
        self.assertTrue(is_unknown("(ENT2)"))

    def test_context_is_kept_in_serialization(self):
        t = parse_triple("A [SEP] r [SEP] B [PREP] in 1999")
        self.assertEqual(t.context, "in 1999")
        self.assertEqual(str(t), "A [SEP] r [SEP] B [PREP] in 1999")
        self.assertEqual(t.tail, "B")   # the context is not part of a field

    def test_duplicate_triples_are_dropped(self):
        parsed = parse_triples([
            "A [SEP] is in [SEP] B",
            "a [SEP] is   in [SEP] B",     # same fact, different spacing/case
            "C [SEP] is in [SEP] D",
        ])
        self.assertEqual([str(t) for t in parsed],
                         ["A [SEP] is in [SEP] B", "C [SEP] is in [SEP] D"])
        self.assertEqual(len(dedupe([T("A", "r", "B"), T("A", "r", "B")])), 1)

    def test_substitute_fills_slots(self):
        t = parse_triple("(ENT1) [SEP] has spouse [SEP] (ENT2)")
        filled = t.substitute({"(ENT1)": "Helena Bonham Carter"})
        self.assertEqual(filled.head, "Helena Bonham Carter")
        self.assertTrue(filled.has_known_entity)


class AlignmentTests(unittest.TestCase):
    def setUp(self):
        self.encoder = WordOverlapEncoder()

    def test_entity_matches_across_positions(self):
        requirement = T("Queen of Hearts", "played by", "(ENT1)")
        pool = [T("Helena Bonham Carter", "played by", "Queen of Hearts")]
        match = align(requirement, pool, self.encoder, threshold=0.4)
        self.assertTrue(match.accepted)
        self.assertTrue(match.field_score("head").crossed)
        self.assertEqual(recovered_value(requirement, match), "Helena Bonham Carter")

    def test_unresolved_slot_is_not_scored(self):
        requirement = T("Queen of Hearts", "played by", "(ENT1)")
        match = align(requirement, [T("Queen of Hearts", "played by", "X")], self.encoder, threshold=0.1)
        self.assertFalse(match.field_score("tail").used)
        self.assertTrue(match.field_score("head").used)

    def test_minimum_aggregation_blocks_partial_match(self):
        # The relation matches exactly but the entity does not; the minimum
        # keeps the pair from being accepted on the strong field alone.
        requirement = T("Queen of Hearts", "played by", "(ENT1)")
        pool = [T("Mad Hatter", "played by", "Johnny Depp")]
        match = align(requirement, pool, self.encoder, threshold=0.6)
        self.assertFalse(match.accepted)
        self.assertLess(match.score, 0.6)

    def test_no_candidates(self):
        self.assertFalse(align(T("A", "r", "B"), [], self.encoder).found)

    def test_real_encoder_short_circuits_literal_matches(self):
        # SentenceEncoder.cosine returns before touching the model, so this
        # needs no weights.
        enc = SentenceEncoder.__new__(SentenceEncoder)
        self.assertEqual(SentenceEncoder.cosine(enc, "Tim  Burton", "tim burton"), 1.0)

    def test_literal_match_scores_one(self):
        # Equal after lowercasing and whitespace collapsing: 1, not whatever
        # the encoder happens to return.
        self.assertEqual(self.encoder.cosine("Tim  Burton", "tim burton"), 1.0)

    def test_document_support_needs_a_value_for_the_open_slot(self):
        # The candidate aligns, but both its sides are placeholders, so no
        # concrete value reaches the open slot: that is not usable support.
        requirement = T("Queen of Hearts", "played by", "(ENT1)")
        pool = [T("Queen of Hearts", "played by", "(ENT7)")]
        match = align(requirement, pool, self.encoder, threshold=0.4)
        self.assertTrue(match.accepted)
        self.assertEqual(recovered_value(requirement, match), "")


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        self.encoder = WordOverlapEncoder()
        self.requirement = T("Queen of Hearts", "played by", "(ENT1)")
        self.supporting = T("Queen of Hearts", "played by", "Helena Bonham Carter")

    def diagnose(self, docs, thinks):
        step = diagnose_step([self.requirement], docs, thinks, self.encoder, threshold=0.5)
        return step.diagnoses[0].state

    def test_grounded(self):
        self.assertIs(self.diagnose([self.supporting], [self.supporting]), State.GROUNDED)

    def test_unused_when_reasoning_ignores_evidence(self):
        self.assertIs(self.diagnose([self.supporting], []), State.UNUSED)

    def test_document_support_without_a_recovered_value_is_not_support(self):
        # The candidate aligns on head and relation but leaves the open slot
        # unfilled, so the requirement is not supported by the documents.
        requirement = T("Queen of Hearts", "played by", "(ENT1)")
        step = diagnose_step(
            [requirement],
            [T("Queen of Hearts", "played by", "(ENT7)")],
            [],
            self.encoder,
            threshold=0.4,
        )
        self.assertEqual(step.diagnoses[0].state, State.MISSING)

    def test_missing_when_neither_side_has_it(self):
        self.assertIs(self.diagnose([], []), State.MISSING)

    def test_open_when_reasoning_has_no_value_yet(self):
        unresolved = T("Queen of Hearts", "played by", "(ENT1)")
        self.assertIs(self.diagnose([], [unresolved]), State.OPEN)

    def test_unsupported_when_value_asserted_without_evidence(self):
        claim = T("Queen of Hearts", "played by", "Anne Hathaway")
        self.assertIs(self.diagnose([], [claim]), State.UNSUPPORTED)

    def test_conflict_when_values_disagree(self):
        claim = T("Queen of Hearts", "played by", "Anne Hathaway")
        self.assertIs(self.diagnose([self.supporting], [claim]), State.CONFLICT)

    def test_values_match_is_equality_or_containment(self):
        self.assertTrue(values_match("United States", "the United States of America"))
        self.assertTrue(values_match("Tim  Burton", "tim burton."))
        self.assertTrue(values_match("Tim Burton", "Burton"))
        self.assertFalse(values_match("Ann", "Bob"))

    def test_values_match_respects_word_boundaries(self):
        # Containment must not fire inside a word: these are different values.
        self.assertFalse(values_match("1946", "11946"))
        self.assertFalse(values_match("Paris", "Parisian"))
        self.assertFalse(values_match("art", "Bart Simpson"))

    def test_slot_propagation_brings_second_hop_into_scope(self):
        first = T("Queen of Hearts", "played by", "(ENT1)")
        second = T("(ENT1)", "has spouse", "(ENT2)")
        docs = [T("Queen of Hearts", "played by", "Helena Bonham Carter")]
        step = diagnose_step([first, second], docs, [], self.encoder, threshold=0.5)
        # Only the first is comparable at this point ...
        self.assertEqual([d.index for d in step.diagnoses], [0])
        # ... but its recovered value is bound and unlocks the second hop.
        self.assertEqual(step.bindings.get("(ENT1)"), "Helena Bonham Carter")
        nxt = diagnose_step([first, second], docs, [], self.encoder, threshold=0.5, bindings=step.bindings)
        self.assertEqual([d.index for d in nxt.diagnoses], [0, 1])

    def test_propagation_can_be_disabled(self):
        first = T("Queen of Hearts", "played by", "(ENT1)")
        second = T("(ENT1)", "has spouse", "(ENT2)")
        docs = [T("Queen of Hearts", "played by", "Helena Bonham Carter")]
        step = diagnose_step(
            [first, second], docs, [], self.encoder, threshold=0.5, propagate_slots=False
        )
        self.assertEqual(step.bindings, {})


class ClaimGroundingTests(unittest.TestCase):
    def setUp(self):
        self.encoder = WordOverlapEncoder()

    def test_unsupported_claim_is_reported(self):
        claims = ground_claims(
            [T("Helena Bonham Carter", "has spouse", "Tim Burton")], [], self.encoder, threshold=0.5
        )
        self.assertEqual(len(claims), 1)
        self.assertIs(claims[0].state, State.UNSUPPORTED)

    def test_claim_with_open_slot_is_skipped(self):
        claims = ground_claims([T("A", "r", "(ENT1)")], [], self.encoder, threshold=0.5)
        self.assertEqual(claims, [])

    def test_claim_already_reported_as_a_requirement_is_not_repeated(self):
        # Requirement "Queen of Hearts played by (ENT1)" and the claim that
        # answers it share a relation and a known entity, so the claim is
        # skipped even though the two triples read differently.
        claim = T("Queen of Hearts", "played by", "Johnny Depp")
        skip = anchor_keys(T("Queen of Hearts", "played by", "(ENT1)"))
        self.assertEqual(ground_claims([claim], [], self.encoder, skip=skip), [])
        self.assertEqual(len(ground_claims([claim], [], self.encoder)), 1)

    def test_supported_claim_is_silent(self):
        fact = T("Helena Bonham Carter", "has spouse", "Tim Burton")
        self.assertEqual(ground_claims([fact], [fact], self.encoder, threshold=0.5), [])


class OfflineTests(unittest.TestCase):
    def build(self):
        question = "Who is the spouse of the actress who plays the Queen of Hearts?"
        requirement = T("Queen of Hearts", "played by", "(ENT1)")
        doc = "Queen of Hearts is played by Helena Bonham Carter."
        extractor = ScriptedExtractor(
            question={question: [requirement]},
            documents={doc: [T("Queen of Hearts", "played by", "Helena Bonham Carter")]},
            thinks={
                "I will search.": [T("Queen of Hearts", "played by", "(ENT1)")],
                "The actress is Anne Hathaway.": [T("Queen of Hearts", "played by", "Anne Hathaway")],
                "The actress is Helena Bonham Carter.": [
                    T("Queen of Hearts", "played by", "Helena Bonham Carter")
                ],
            },
        )
        verifier = Verifier(
            extractor,
            encoder=WordOverlapEncoder(),
            config=VerifierConfig(threshold=0.5),
        )
        return question, doc, verifier

    def test_claim_is_judged_against_earlier_evidence_only(self):
        question, doc, verifier = self.build()
        # The step asserts the right value, but its own search has not
        # returned yet: offline, that claim had no evidence behind it.
        trajectory = Trajectory(
            uid="t1",
            question=question,
            turns=[Turn(think="The actress is Helena Bonham Carter.", documents=[doc])],
        )
        result = audit(trajectory, verifier)
        self.assertTrue(result.error)

    def test_grounded_trajectory_is_clean(self):
        question, doc, verifier = self.build()
        trajectory = Trajectory(
            uid="t2",
            question=question,
            turns=[
                Turn(think="I will search.", documents=[doc]),
                Turn(think="The actress is Helena Bonham Carter.", documents=[]),
            ],
        )
        result = audit(trajectory, verifier)
        self.assertFalse(result.error, result.reasons())

    def test_unsupported_claim_flags_the_trajectory(self):
        question, doc, verifier = self.build()
        trajectory = Trajectory(
            uid="t3",
            question=question,
            turns=[
                Turn(think="I will search.", documents=[doc]),
                Turn(think="The actress is Anne Hathaway.", documents=[]),
            ],
        )
        result = audit(trajectory, verifier)
        self.assertTrue(result.error)
        self.assertTrue(any("conflict" in r for r in result.reasons()))

    def test_requirement_never_retrieved_is_missing(self):
        question, _, verifier = self.build()
        trajectory = Trajectory(
            uid="t4", question=question, turns=[Turn(think="I will search.", documents=[])]
        )
        result = audit(trajectory, verifier)
        self.assertTrue(result.error)
        self.assertEqual(result.final_missing, [0])

    def test_score_counts_against_labels(self):
        question, doc, verifier = self.build()
        clean = audit(
            Trajectory(
                uid="t2",
                question=question,
                turns=[
                    Turn(think="I will search.", documents=[doc]),
                    Turn(think="The actress is Helena Bonham Carter.", documents=[]),
                ],
            ),
            verifier,
        )
        bad = audit(
            Trajectory(
                uid="t3",
                question=question,
                turns=[
                    Turn(think="I will search.", documents=[doc]),
                    Turn(think="The actress is Anne Hathaway.", documents=[]),
                ],
            ),
            verifier,
        )
        metrics = score([clean, bad], {"t2": False, "t3": True})
        self.assertEqual((metrics["tp"], metrics["tn"], metrics["fp"], metrics["fn"]), (1, 1, 0, 0))
        self.assertAlmostEqual(metrics["recall"], 1.0)


class OnlineTests(unittest.TestCase):
    def _step_with_open_requirement(self):
        """One requirement the reasoning addresses but cannot yet fill: OPEN."""
        encoder = WordOverlapEncoder()
        requirement = T("Queen of Hearts", "played by", "(ENT1)")
        think = T("Queen of Hearts", "played by", "(ENT1)")
        return diagnose_step([requirement], [], [think], encoder, threshold=0.5)

    def test_feedback_follows_the_published_template(self):
        encoder = WordOverlapEncoder()
        requirement = T("Queen of Hearts", "played by", "(ENT1)")
        claim = T("Queen of Hearts", "played by", "Anne Hathaway")
        step = diagnose_step([requirement], [], [claim], encoder, threshold=0.5)
        text = build_feedback(step).text
        self.assertTrue(text.strip().startswith("<vg_hint>"))
        self.assertTrue(text.strip().endswith("</vg_hint>"))
        self.assertIn("Question requirement 1: Queen of Hearts played by", text)
        self.assertIn("Status: unsupported.", text)

    def test_unresolved_requirement_suggests_a_search(self):
        encoder = WordOverlapEncoder()
        requirement = T("Ho Ching", "has spouse", "(ENT1)")
        step = diagnose_step([requirement], [], [], encoder, threshold=0.5)
        text = build_feedback(step).text
        self.assertIn("Status: not found yet in retrieved evidence.", text)
        self.assertIn('Suggested next search: "Ho Ching" has spouse.', text)

    def test_grounded_step_is_confirmed_not_corrected(self):
        encoder = WordOverlapEncoder()
        fact = T("Queen of Hearts", "played by", "Helena Bonham Carter")
        step = diagnose_step([T("Queen of Hearts", "played by", "(ENT1)")], [fact], [fact], encoder, threshold=0.5)
        text = build_feedback(step).text
        self.assertIn("Status: found in retrieved evidence.", text)
        self.assertIn("Evidence value: Helena Bonham Carter.", text)
        self.assertNotIn("Suggested next search:", text)   # nothing left to look for

    def test_online_sees_the_current_turn_documents(self):
        question = "Who plays the Queen of Hearts?"
        doc = "Queen of Hearts is played by Helena Bonham Carter."
        fact = T("Queen of Hearts", "played by", "Helena Bonham Carter")
        extractor = ScriptedExtractor(
            question={question: [T("Queen of Hearts", "played by", "(ENT1)")]},
            documents={doc: [fact]},
            thinks={"The actress is Helena Bonham Carter.": [fact]},
        )
        verifier = Verifier(extractor, encoder=WordOverlapEncoder(), config=VerifierConfig(threshold=0.5))
        steering = OnlineSteering(verifier, question)
        # Offline the same step is unsupported; online the document just
        # retrieved already counts, so the requirement comes out grounded.
        text = steering.step("The actress is Helena Bonham Carter.", [doc]).text
        self.assertIn("Status: found in retrieved evidence.", text)
        self.assertNotIn("Status: unsupported.", text)


    def test_content_requirements_drops_the_search_line(self):
        step = self._step_with_open_requirement()
        full = build_feedback(step).text
        reqs = build_feedback(step, content=REQUIREMENTS).text
        self.assertIn("Suggested next search:", full)
        self.assertNotIn("Suggested next search:", reqs)
        self.assertIn("Question requirement 1:", reqs)

    def test_content_query_keeps_only_the_search_lines(self):
        step = self._step_with_open_requirement()
        text = build_feedback(step, content=QUERY).text
        self.assertIn("Suggested next search:", text)
        self.assertNotIn("Question requirement", text)
        self.assertNotIn("Status:", text)
        self.assertNotIn("Evidence notes", text)      # no header in this mode

    def test_unknown_content_is_rejected(self):
        with self.assertRaises(ValueError):
            build_feedback(self._step_with_open_requirement(), content="everything")

class ExtractorParsingTests(unittest.TestCase):
    def test_parse_output_drops_fences_and_prose(self):
        text = "```\nA [SEP] r [SEP] B\nthis line is prose\nC [SEP] s [SEP] D\n```"
        triples = parse_output(text)
        self.assertEqual([str(t) for t in triples], ["A [SEP] r [SEP] B", "C [SEP] s [SEP] D"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
