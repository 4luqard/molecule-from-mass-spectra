"""metric.py, the competition's metric: the examples its documentation gives, run as doctests."""
import doctest

import metric


def test_the_metric_scores_its_documented_examples():
    """Reciprocal rank of the first right guess, averaged over molecules; tautomer-canonical InChIKey14 matching that
    ignores stereochemistry; and the errors a malformed submission or solution raises, as metric.score shows them"""
    results = doctest.testmod(metric)
    assert results.attempted >= 9 and results.failed == 0, results
