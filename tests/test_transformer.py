import numpy as np
import pytest

torch = pytest.importorskip("torch")

from plj import transformer as TF


def test_mirror_permutation_swaps_left_and_right():
    perm = TF.mirror_permutation(29)
    assert perm[:4] == [2, 3, 0, 1] and sorted(perm) == list(range(29))
    assert perm[24:] == list(range(24, 29))


def test_augment_keeps_shape_and_mirror_is_an_involution():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(8, 64, 29)
    y, none = TF._augment(x, TF.mirror_permutation(29), gen)
    assert y.shape == x.shape and torch.isfinite(y).all() and none is None
    perm = TF.mirror_permutation(29)
    m = x[:, :, perm].clone()
    m[:, :, 0:24:2] *= -1
    mm = m[:, :, perm].clone()
    mm[:, :, 0:24:2] *= -1
    assert torch.allclose(mm, x)


def test_scores_learn_a_separable_toy_problem():
    rng = np.random.default_rng(0)
    n = 120
    X = rng.normal(0, 0.05, (n, 29, 64)).astype(np.float32)
    y = (np.arange(n) % 3 == 0).astype(int)
    X[y == 1, 24, 30:40] += 1.0                    # no-lifts: the bar sinks in the middle of the lift
    lifts = np.array([["squat", "bench", "deadlift"][i % 3] for i in range(n)])
    F = rng.normal(size=(n, 4))
    F[:, 1] = np.nan
    p = TF.scores(X[:90], lifts[:90], y[:90], X[90:], lifts[90:], F[:90], F[90:], seeds=1, epochs=25)
    assert p.shape == (30,) and ((p >= 0) & (p <= 1)).all()
    assert p[y[90:] == 1].mean() > p[y[90:] == 0].mean() + 0.3


def test_limb_graph():
    hop = TF.limb_hops()
    assert (hop == hop.T).all() and (np.diag(hop) == 0).all()
    names = TF.LIMB_NAMES
    assert hop[names.index("thigh L"), names.index("shin L")] == 1         # share the knee
    assert hop[names.index("thigh L"), names.index("forearm L")] >= 3


def test_model_shapes_and_attention_map():
    m = TF.build_model(29, 6, 64)
    x = torch.randn(3, 64, 29)
    lift = torch.tensor([0, 1, 2])
    assert m(x, lift, torch.randn(3, 6), torch.ones(3)).shape == (3,)
    att = TF.limb_attention(m, np.random.randn(2, 29, 64).astype(np.float32), ["squat", "bench"])
    assert att.shape == (2, 64, 12) and np.isfinite(att).all()


def test_image_stream_is_mirrored_and_retimed_with_the_pose():
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(64, 64, 29)
    img = torch.zeros(64, 64, 2, 8, dtype=torch.float16)
    img[:, :, 1] = 1.0                                   # features of the mirrored crops
    _, im = TF._augment(x, TF.mirror_permutation(29), gen, img)
    assert im.shape == (64, 64, 8)
    per_sample = im.mean(dim=(1, 2))
    assert set(per_sample.round().tolist()) == {0.0, 1.0}            # both versions are used
    assert torch.allclose(per_sample, per_sample.round())            # one version per sample, whole lift


def test_token_graph_with_image_token():
    h = TF.token_hops(True, True)
    assert h.shape == (14, 14) and (h == h.T).all() and (np.diag(h) == 0).all()
    assert (h[13, :13] == h.max()).all()                             # the image token has its own index
    assert TF.token_hops(False, True).shape == (1, 1)


def test_hybrid_and_image_only_models():
    x = torch.randn(3, 64, 29)
    lift = torch.tensor([0, 1, 2])
    img = torch.randn(3, 64, 16)
    hyb = TF.build_model(29, 6, 64, n_img=16)
    assert hyb(x, lift, torch.randn(3, 6), torch.ones(3), img=img).shape == (3,)
    assert hyb(x, lift, img=img, img_on=torch.tensor([1.0, 0.0, 1.0])).shape == (3,)
    only = TF.build_model(29, 0, 64, n_img=16, use_pose=False)
    assert only(x, lift, img=img).shape == (3,)


def test_image_only_transformer_learns_from_the_images():
    rng = np.random.default_rng(0)
    n = 120
    X = rng.normal(0, 0.05, (n, 29, 64)).astype(np.float32)          # the pose says nothing
    y = (np.arange(n) % 3 == 0).astype(int)
    I = rng.normal(0, 1.0, (n, 64, 2, 16)).astype(np.float16)
    I[y == 1, 20:44, :, 3] += 2.0                                      # no-lifts look different
    lifts = np.array([["squat", "bench", "deadlift"][i % 3] for i in range(n)])
    p = TF.scores(X[:90], lifts[:90], y[:90], X[90:], lifts[90:], seeds=1, epochs=25,
                  I_tr=I[:90], I_te=I[90:], use_pose=False)
    assert p[y[90:] == 1].mean() > p[y[90:] == 0].mean() + 0.3


def test_card_output_trains_and_returns_card_probabilities():
    rng = np.random.default_rng(0)
    n = 90
    X = rng.normal(0, 0.05, (n, 29, 64)).astype(np.float32)
    y = (np.arange(n) % 3 == 0).astype(int)
    X[y == 1, 24, 20:44] += 1.0
    cards = np.where(y == 1, np.where(np.arange(n) % 2 == 0, "red", "yellow"), "good")
    lifts = np.array([["squat", "bench", "deadlift"][i % 3] for i in range(n)])
    p, pc = TF.scores(X[:70], lifts[:70], y[:70], X[70:], lifts[70:], seeds=1, epochs=5,
                      cfg={"card_aux": 0.5}, card_tr=cards[:70], return_cards=True)
    assert p.shape == (20,) and pc.shape == (20, 4) and np.allclose(pc.sum(1), 1, atol=1e-4)
    p2, pc2 = TF.scores(X[:70], lifts[:70], y[:70], X[70:], lifts[70:], seeds=1, epochs=2, return_cards=True)
    assert pc2 is None                                       # no card output unless asked for


def test_seed_networks_are_returned_and_average_to_the_score():
    rng = np.random.default_rng(1)
    n = 60
    X = rng.normal(0, 0.05, (n, 29, 64)).astype(np.float32)
    y = (np.arange(n) % 3 == 0).astype(int)
    lifts = np.array([["squat", "bench", "deadlift"][i % 3] for i in range(n)])
    sd = {}
    p = TF.scores(X[:45], lifts[:45], y[:45], X[45:], lifts[45:], seeds=2, epochs=2, out_seeds=sd)
    assert sd["p"].shape == (2, 15) and np.allclose(sd["p"].mean(0), p, atol=1e-6)
    sd1 = {}
    p1, pc1 = TF.scores(X[:45], lifts[:45], np.zeros(45, int), X[45:], lifts[45:], seeds=3, return_cards=True,
                        out_seeds=sd1)                        # one class only: constant, still the same shapes
    assert pc1 is None and sd1["p"].shape == (3, 15)
