from docshell_r1.spo import cosine_similarity_matrix, spo_advantages


def test_cosine_similarity_matrix():
    sim = cosine_similarity_matrix([[1, 0], [0, 1], [1, 0]])
    assert sim.shape == (3, 3)
    assert sim[0, 2] == 1.0


def test_spo_advantages():
    out = spo_advantages([1.0, 0.0], [[1, 0], [0, 1]], normalize=False)
    assert len(out["advantages"]) == 2
    assert len(out["baselines"]) == 2
