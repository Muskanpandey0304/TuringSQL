"""Regression gate (PROJECT_PLAN.md section 10): fixed predictions must keep getting the same score.

Runs on the small fixture database, so CI can check the grader without the Olist data. If a change to the grader or
the safety rules is intended, update the expected values here and say why in docs/DECISIONS.md.
"""
import pytest

from turingsql.eval.execution import score

ALL = "SELECT order_id, review_score FROM fact_orders"
BY_SCORE = "SELECT order_id FROM fact_orders ORDER BY review_score"
AVG = "SELECT AVG(review_score) FROM fact_orders"                     # 8/3
COUNT = "SELECT COUNT(*) FROM fact_orders"                            # 3
NOTE = "SELECT note FROM fact_orders WHERE order_id = 'o3'"           # NULL
ENDLESS = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT x FROM c"

# (gold SQL, order matters, model reply, strict, relaxed, error)
CASES = [
    (COUNT, False, "SELECT COUNT(*) FROM fact_orders", True, True, None),
    (COUNT, False, "```sql\nSELECT COUNT(order_id) FROM fact_orders;\n```", True, True, None),
    (COUNT, False, "SELECT 3.0", True, True, None),
    (COUNT, False, "SELECT 4", False, False, None),
    (COUNT, False, "SELECT COUNT(*), 1 FROM fact_orders", False, True, None),
    (COUNT, False, "SELECT '3'", True, True, None),                      # current rule: text '3' equals 3
    (AVG, False, "SELECT ROUND(AVG(review_score), 2) FROM fact_orders", True, True, None),
    (AVG, False, "SELECT 3", False, False, None),
    (AVG, False, "SELECT 2.7", True, True, None),
    (AVG, False, "SELECT 2.6", False, False, None),
    (ALL, False, "SELECT order_id, review_score FROM fact_orders ORDER BY order_id DESC", True, True, None),
    (ALL, False, "SELECT review_score, order_id FROM fact_orders", True, True, None),
    (ALL, False, "SELECT order_id, review_score, is_late FROM fact_orders", False, True, None),
    (ALL, False, "SELECT order_id FROM fact_orders", False, False, None),
    (ALL, False, "SELECT order_id, review_score FROM fact_orders LIMIT 2", False, False, None),
    (BY_SCORE, True, "SELECT order_id FROM fact_orders ORDER BY review_score", True, True, None),
    (BY_SCORE, True, "SELECT order_id FROM fact_orders ORDER BY review_score DESC", False, False, None),
    (NOTE, False, "SELECT NULL", True, True, None),
    (NOTE, False, "SELECT 0", False, False, None),
    (COUNT, False, "", False, False, "empty_sql"),
    (COUNT, False, "DELETE FROM fact_orders", False, False, "unsafe"),
    (COUNT, False, "SELECT 3; DROP TABLE fact_orders", True, True, None),    # only the first statement is run
    (COUNT, False, "SELECT 'Ancestor\\'s Chosen')", False, False, "unsafe"),
    (COUNT, False, "SELECT nope FROM fact_orders", False, False, "exec_error"),
    (COUNT, False, "SELECT COUNT(*) FROM missing", False, False, "exec_error"),
    (COUNT, False, "SELECT randomblob(400000000)", False, False, "exec_error"),
    (COUNT, False, ENDLESS, False, False, "too_many_rows"),
]


@pytest.mark.parametrize("gold, ordered, reply, strict, relaxed, error", CASES)
def test_score_is_unchanged(tiny_db, gold, ordered, reply, strict, relaxed, error):
    s = score(tiny_db, gold, reply, ordered)
    assert (s.correct, s.correct_relaxed, s.error) == (strict, relaxed, error)
