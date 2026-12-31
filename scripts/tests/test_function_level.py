import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'eval' / 'scripts'))

import function_level


def row(start, end, kind, name, part=None):
    return (start, end, 'java', kind, name, part)


def hit_score(span, answer, rivals):
    task = {
        'ground_truth': [{'file_path': 'a.java', 'line_start': answer[0], 'line_end': answer[1]}],
        'rivals': rivals,
    }
    hit = {'file_path': 'a.java', 'line_start': span[0], 'line_end': span[1]}
    return function_level.reciprocal_rank({'results': [hit]}, task)


class FunctionLevelTests(unittest.TestCase):
    def test_enclosing_class_is_not_a_hit_for_its_method(self):
        self.assertEqual(hit_score((10, 16), (10, 16), [(5, 20)]), 1.0)
        self.assertEqual(hit_score((5, 20), (10, 16), [(5, 20)]), 0.0)

    def test_enclosing_class_is_not_a_hit_after_its_comment_is_blanked(self):
        method = {'doc': (11, 11), 'rivals': [(1, 17)]}
        holder = {'doc': (1, 8), 'rivals': [(11, 16)]}
        function_level.strip_rivals([method, holder])
        self.assertEqual(method['rivals'], [(9, 17)])
        self.assertEqual(holder['rivals'], [(12, 16)])
        self.assertEqual(hit_score((9, 17), (12, 16), method['rivals']), 0.0)
        self.assertEqual(hit_score((12, 16), (12, 16), method['rivals']), 1.0)

    def test_split_class_is_joined_across_a_nested_class(self):
        rows = [
            row(1, 200, 'class', 'Outer', 1),
            row(3, 7, 'class', 'Inner'),
            row(201, 300, 'class', 'Outer', 2),
        ]
        self.assertEqual(function_level.containers(rows), [(1, 300, 'class'), (3, 7, 'class')])

    def test_part_of_a_split_class_is_not_a_hit_for_its_method(self):
        rows = [
            row(1, 200, 'class', 'Outer', 1),
            row(201, 212, 'class', 'Outer', 2),
            row(203, 211, 'method', 'evict'),
        ]
        lines = ['x'] * 212
        lines[202] = '/** Drops the oldest entries over the limit. */'
        [task] = function_level.file_candidates('a.java', rows, lines)
        answer = (task['start'], task['end'])
        self.assertEqual((task['kind'], answer), ('method', (204, 211)))
        self.assertEqual(hit_score((201, 212), answer, task['rivals']), 0.0)
        self.assertEqual(hit_score((203, 211), answer, task['rivals']), 1.0)

    def test_comment_sharing_a_line_with_code_is_skipped(self):
        for lines in (
            ['/** Keeps entries. */ class Cache {', '}'],
            ['// Keeps entries.', '/* internal */ class Cache {', '}'],
        ):
            self.assertIsNone(function_level.leading_comment(lines, 1, len(lines)))
        self.assertEqual(
            function_level.leading_comment(['/** Keeps entries. */', 'class Cache {', '}'], 1, 3),
            (1, 1, 'Keeps entries.'),
        )


if __name__ == '__main__':
    unittest.main()
