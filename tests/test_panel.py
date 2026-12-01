from plj.train_eval import panel_votes

J3 = ("a", "b", "c")
JURY = ("d", "e")


def _votes(**lights):
    """lights: judge -> string of R (red) / W (white), one letter per attempt 0, 1, 2, ..."""
    return {j: {i: ch == "R" for i, ch in enumerate(s)} for j, s in lights.items()}


def test_majority_of_three():
    v = _votes(a="RRWW", b="RWWR", c="RWWW")
    out = panel_votes(range(4), v, {}, J3)
    assert [q["no"] for q in out] == [True, False, False, False]
    assert [q["red"] for q in out] == [3, 1, 0, 1]
    assert not any(q["jury"] for q in out)


def test_jury_only_on_splits_and_equals_majority_of_five():
    # attempt 0: 3-0 red, jury white -> stays red; 1: 2-1 red, jury both white -> overturned to good;
    # 2: 2-1 red, jury split -> stays red; 3: 1-2, jury both red -> overturned to no-lift
    v = _votes(a="RRRR", b="RRRW", c="RWWW", d="WWRR", e="WWWR")
    out = panel_votes(range(4), v, {}, J3, JURY)
    assert [q["no"] for q in out] == [True, False, True, True]
    assert [q["jury"] for q in out] == [False, True, True, True]
    for i, q in enumerate(out):                      # same as a plain majority of all five
        assert q["no"] == (sum(v[j][i] for j in J3 + JURY) >= 3)


def test_card_is_most_common_among_red_lights():
    v = _votes(a="RR", b="RR", c="RR")
    cards = {"a": {0: "red", 1: "yellow"}, "b": {0: "blue", 1: "blue"}, "c": {0: "blue", 1: "-"}}
    out = panel_votes(range(2), v, cards, J3)
    assert out[0]["card"] == "blue"                  # 2 x blue beats 1 x red
    assert out[1]["card"] == "yellow"                # tie yellow / blue -> the first judge's card
    good = panel_votes(range(1), _votes(a="R", b="W", c="W"), {"a": {0: "red"}}, J3, fallback={0: "blue"})
    assert good[0]["card"] is None                   # a good lift has no card


def test_fallback_card_when_no_red_light_has_one():
    # only b and c (no card output) give red lights: the card comes from the fallback (rule book)
    v = _votes(a="WR", b="RR", c="RR")
    out = panel_votes(range(2), v, {"a": {0: "-", 1: "yellow"}}, J3, fallback={0: "red", 1: "blue"})
    assert out[0]["card"] == "red"                   # no red light with a card -> fallback
    assert out[1]["card"] == "yellow"                # a red light with a card wins over the fallback
    assert panel_votes(range(1), v, {}, J3)[0]["card"] is None


def test_card_preference_breaks_ties():
    v = _votes(a="R", b="R", c="W")
    cards = {"a": {0: "blue"}, "b": {0: "yellow"}}
    assert panel_votes(range(1), v, cards, J3)[0]["card"] == "blue"                    # list order
    assert panel_votes(range(1), v, cards, J3, card_pref=("b",))[0]["card"] == "yellow"  # preferred judge
