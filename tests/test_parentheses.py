"""Nested round parentheses: recognition, structure, evidence, and comparison."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from inkequate.expr import (compare, node, signature, subtree_ink, validate, walk)
from inkequate.recognition.ink import read_strokes
from inkequate.recognition.suggest import OfflineSuggester, SuggestionError
from inkequate.review import Reviews
from inkequate.web import samples

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = {row["id"]: row for row in json.loads((ROOT / "samples" / "boards.json").read_bytes())}


class ParenthesisRecognition(TestCase):
    def setUp(self):
        self.adapter = OfflineSuggester()

    def suggest(self, key):
        strokes = read_strokes(EXAMPLES[key]["strokes"])
        tree = self.adapter.suggest(strokes)
        validate(tree, {stroke.id for stroke in strokes})
        return strokes, tree

    def test_grouped_power_attaches_superscript_to_the_whole_group(self):
        strokes, tree = self.suggest("grouped")
        self.assertEqual(tree["kind"], "scripts")
        group, sup = tree["children"]["base"], tree["children"]["sup"]
        self.assertEqual(group["kind"], "group")
        self.assertEqual(sup["value"], "2")
        body = group["children"]["body"]
        self.assertEqual(body["kind"], "binary")
        self.assertEqual(body["value"], "+")
        self.assertEqual(body["children"]["left"]["value"], "x")
        self.assertEqual(body["children"]["right"]["value"], "y")
        # The two fence strokes belong to the group and to no other node.
        self.assertEqual(group["ink"], ["s1", "s7"])
        self.assertCountEqual(subtree_ink(tree), [stroke.id for stroke in strokes])
        owners = [stroke for part in walk(tree) for stroke in part["ink"]]
        self.assertEqual(len(owners), len(set(owners)))

    def test_nested_groups_keep_their_own_structure_and_ink(self):
        strokes, tree = self.suggest("nested-parens")
        outer = tree["children"]["base"]
        inner = outer["children"]["body"]
        self.assertEqual(outer["kind"], "group")
        self.assertEqual(inner["kind"], "group")
        self.assertEqual(inner["children"]["body"]["kind"], "binary")
        self.assertEqual(outer["ink"], ["s1", "s9"])
        self.assertEqual(inner["ink"], ["s2", "s8"])
        self.assertCountEqual(subtree_ink(tree), [stroke.id for stroke in strokes])

    def test_rendered_fences_point_back_at_their_pen_strokes(self):
        import re
        from inkequate.expression.layout import render
        _, tree = self.suggest("nested-parens")
        svg = render(tree)
        for stroke_id in ("s1", "s2", "s8", "s9"):
            self.assertIn(f'data-stroke="{stroke_id}"', svg)
        rendered_nodes = set(re.findall(r'data-node="([^"]+)"', svg))
        self.assertEqual(rendered_nodes, {part["id"] for part in walk(tree)})

    def test_missing_or_crossed_fence_names_the_stroke_and_rejects_the_draft(self):
        base = EXAMPLES["grouped"]["strokes"]
        without_closing = [stroke for index, stroke in enumerate(base, 1) if index != 7]
        with self.assertRaisesRegex(SuggestionError, "s1"):
            self.adapter.suggest(read_strokes(without_closing))
        lone_close = json.loads(json.dumps(base[6]))
        with self.assertRaisesRegex(SuggestionError, "s1"):
            self.adapter.suggest(read_strokes([lone_close]))
        # A closer drawn to the left of its opener cannot pair; the orphan
        # fence is named and the draft is rejected.
        opener = json.loads(json.dumps(base[0]))
        closer = json.loads(json.dumps(base[6]))
        shifted_closer = [[x - 120, y] for x, y in closer]
        with self.assertRaisesRegex(SuggestionError, r"s1|s2"):
            self.adapter.suggest(read_strokes([opener, shifted_closer]))
        with self.assertRaisesRegex(SuggestionError, "enclose nothing"):
            self.adapter.suggest(read_strokes([base[0], base[6]]))

    def test_wrong_way_pair_is_rejected_at_the_grouping_layer(self):
        from inkequate.recognition.ink import Box
        from inkequate.recognition.suggest import Mark, group_parentheses
        content = Mark(Box(60, 100, 80, 130), "x", ("x1",))
        # Scanned as '(' then ')', but the opener's box starts to the right.
        opener = Mark(Box(90, 90, 100, 140), "(", ("p1",))
        closer = Mark(Box(40, 90, 50, 140), ")", ("p2",))
        with self.assertRaisesRegex(SuggestionError, "p1.*p2"):
            group_parentheses([opener, content, closer], 0)

    def test_stroke_crossing_a_fence_is_named_and_rejected(self):
        base = json.loads(json.dumps(EXAMPLES["grouped"]["strokes"]))
        for point in base[5]:
            if point[0] > 230:
                point[0] += 40
        with self.assertRaisesRegex(SuggestionError, r"s6.*(s1|s7)"):
            self.adapter.suggest(read_strokes(base))

    def test_failed_suggestion_leaves_no_board_behind(self):
        with TemporaryDirectory() as folder:
            reviews = Reviews(Path(folder) / "boards.sqlite3")
            base = EXAMPLES["grouped"]["strokes"]
            without_closing = [stroke for index, stroke in enumerate(base, 1) if index != 7]
            with self.assertRaises(ValueError):
                reviews.create(without_closing, "Broken fence")
            self.assertEqual(reviews.list(), [])


class ParenthesisComparison(TestCase):
    def test_extra_parentheses_are_ignored_by_polynomial_comparison(self):
        plain = node("binary", value="+",
                     left=node("atom", value="x", ink=("a",)),
                     right=node("atom", value="y", ink=("b",)))
        wrapped = node("group", ink=("p", "q"),
                       body=node("binary", value="+",
                                 left=node("group", ink=("r", "t"),
                                           body=node("atom", value="x", ink=("a",))),
                                 right=node("atom", value="y", ink=("b",))))
        self.assertNotEqual(signature(plain), signature(wrapped))
        self.assertEqual(compare(plain, wrapped)["result"], "equivalent")

    def test_grouping_that_changes_the_math_is_still_detected(self):
        y_squared = node("scripts",
                         base=node("atom", value="y", ink=("y",)),
                         sup=node("atom", value="2", ink=("2",)))
        x_plus_y_squared = node("binary", value="+",
                                left=node("atom", value="x", ink=("x",)), right=y_squared)
        grouped_power = node("scripts",
                             base=node("group", ink=("p", "q"),
                                       body=node("binary", value="+",
                                                 left=node("atom", value="x", ink=("x",)),
                                                 right=node("atom", value="y", ink=("y",)))),
                             sup=node("atom", value="2", ink=("2",)))
        self.assertEqual(compare(x_plus_y_squared, grouped_power)["result"], "different")

    def test_grouped_sample_compares_equivalent_to_its_ungrouped_expansion(self):
        adapter = OfflineSuggester()
        grouped = adapter.suggest(read_strokes(EXAMPLES["grouped"]["strokes"]))
        expansion = node(
            "scripts",
            base=node("binary", value="+",
                      left=node("atom", value="x", ink=("x1", "x2")),
                      right=node("atom", value="y", ink=("y1",))),
            sup=node("atom", value="2", ink=("p2",)))
        self.assertEqual(compare(grouped, expansion)["result"], "equivalent")


class ParenthesisSamplesLoaded(TestCase):
    def test_samples_are_offered(self):
        offered = {row["id"] for row in samples().values()}
        self.assertIn("grouped", offered)
        self.assertIn("nested-parens", offered)
