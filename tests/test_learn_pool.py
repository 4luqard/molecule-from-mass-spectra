"""scripts/validation/learn_pool.py: fresh natural products' dumps as one more scope of the GBM pool ranker's training"""
import numpy as np

from scripts.validation import learn_pool as lp


def _molecule(keys: list[str], answers: set, molecule: int, pooled: bool = True):
    pool = {"key": np.array(keys), "fz": np.linspace(1.0, 0.0, len(keys)), "documentation": np.zeros(len(keys)),
            "seen": np.zeros(len(keys))} if pooled else None
    return lp.tf.Molecule("natural1", molecule, answers, None, pool, None)


def test_natural_products_share_one_weight_among_the_molecules_whose_pool_holds_the_answer():
    """Each natural product with its answer among its pool candidates weighs weight / their number; others are left out"""
    molecules = [_molecule(["A", "B", "C"], {"B"}, 0), _molecule(["D", "E"], {"Z"}, 1),
                 _molecule(["F", "G"], {"F"}, 2), _molecule([], {"H"}, 3, pooled=False)]
    groups = lp.natural_groups(molecules, 0.5)
    assert [answer.tolist() for _, answer, _ in groups] == [[1], [0]]
    assert [weight for _, _, weight in groups] == [0.25, 0.25]
    assert groups[0][0].shape == (3, len(lp.GBM_FEATURES))
    np.testing.assert_array_equal(groups[1][0], lp.gbm_features(molecules[2]))


def test_no_natural_products_add_no_groups():
    assert lp.natural_groups([], 0.5) == []
