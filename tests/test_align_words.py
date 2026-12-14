import numpy as np
import pytest

from hwclone.align.words import (
    Token,
    assign_page_words,
    assign_tokens,
    assign_words,
    segment_units,
    tokenize_line,
    tokenize_words,
)


def letter(x: float, *, top: float = 100.0, bottom: float = 120.0) -> np.ndarray:
    """A small diagonal stroke with an 8-unit x extent, like one written letter."""
    return np.array([[x, top], [x + 4.0, 0.5 * (top + bottom)], [x + 8.0, bottom]])


def dot(x: float, *, base: float = 120.0) -> np.ndarray:
    return np.array([[x, base - 2.0], [x + 1.0, base - 1.0], [x + 1.0, base]])


def word(x: float, n_letters: int) -> list[np.ndarray]:
    return [letter(x + 12.0 * i) for i in range(n_letters)]


def test_tokenize_keeps_case_compounds_decimals_and_drops_punctuation():
    assert tokenize_words("Hello, well-known world 1.5x!") == [
        "Hello",
        "well-known",
        "world",
        "1.5x",
    ]
    assert tokenize_words("don’t stop.") == ["don't", "stop"]
    assert tokenize_words("1 . 2x and 0 , 4") == ["1.2x", "and", "0", "4"]
    assert tokenize_words("") == []


def test_segment_units_orders_strokes_left_to_right():
    strokes = [letter(24.0), letter(0.0), letter(12.0)]
    units = segment_units(strokes)
    order = [float(np.mean([strokes[i][:, 0].mean() for i in unit])) for unit in units]
    assert order == sorted(order)
    assert len(units) == 3


def test_assigns_two_well_spaced_words():
    strokes = [*word(0.0, 2), *word(60.0, 5)]
    assigned = assign_words(strokes, ["hi", "there"])
    assert [w for w, _ in assigned] == ["hi", "there"]
    assert sorted(assigned[0][1]) == [0, 1]
    assert sorted(assigned[1][1]) == [2, 3, 4, 5, 6]


def test_trailing_punctuation_is_not_part_of_a_word():
    strokes = [*word(0.0, 2), dot(24.0), *word(60.0, 3)]
    assigned = assign_words(strokes, ["go", "now"])
    assert [sorted(ids) for _, ids in assigned] == [[0, 1], [3, 4, 5]]


def test_line_spanning_rule_is_treated_as_a_decoration():
    rule = np.array([[0.0, 120.0], [60.0, 120.0], [130.0, 120.0]])
    strokes = [rule, *word(20.0, 2)]
    assigned = assign_words(strokes, ["ab"])
    assert len(assigned) == 1
    assert 0 not in assigned[0][1]
    assert sorted(assigned[0][1]) == [1, 2]


def test_abstains_when_there_are_more_words_than_ink_units():
    strokes = [letter(0.0)]
    assert assign_words(strokes, ["one", "two"]) == []


@pytest.mark.parametrize("text", ["", "   ", "!!!"])
def test_no_ink_or_no_words_yields_nothing(text):
    strokes = word(0.0, 2)
    assert assign_words(strokes, tokenize_words(text)) == []


def test_page_alignment_splits_words_between_ink_lines():
    lines = [word(0.0, 3), word(0.0, 3)]
    assigned = assign_page_words(lines, ["abc", "def"])
    assert [[w for w, _ in group] for group in assigned] == [["abc"], ["def"]]
    assert sorted(assigned[0][0][1]) == [0, 1, 2]
    assert sorted(assigned[1][0][1]) == [0, 1, 2]


def test_page_alignment_leaves_blank_lines_empty():
    lines = [word(0.0, 3), [], word(0.0, 3)]
    assigned = assign_page_words(lines, ["ab", "cd"])
    assert [[w for w, _ in group] for group in assigned] == [["ab"], [], ["cd"]]


def test_page_alignment_places_all_words_across_reflowed_lines():
    lines = [word(0.0, 2), word(0.0, 5)]
    assigned = assign_page_words(lines, ["hi", "there"])
    assert [[w for w, _ in group] for group in assigned] == [["hi"], ["there"]]
    assert sorted(assigned[1][0][1]) == [0, 1, 2, 3, 4]


def test_page_alignment_without_words_is_all_empty():
    lines = [word(0.0, 2), word(0.0, 2)]
    assert assign_page_words(lines, []) == [[], []]


def math_line() -> list[np.ndarray]:
    """Ink for ``[x<=3]``: bracket, x, a two-glyph <=, a 3, and a closing bracket."""
    return [
        np.array([[7.0, 120.0], [4.0, 117.0], [4.0, 82.0], [7.0, 79.0]]),  # 0 [
        np.array([[0.0, 90.0], [9.0, 110.0]]),  # 1 x
        np.array([[9.0, 90.0], [0.0, 110.0]]),  # 2 x
        np.array([[14.0, 94.0], [21.0, 100.0]]),  # 3 <
        np.array([[21.0, 100.0], [14.0, 106.0]]),  # 4 <
        np.array([[24.0, 97.0], [32.0, 97.0]]),  # 5 =
        np.array([[24.0, 103.0], [32.0, 103.0]]),  # 6 =
        np.array([[36.0, 88.0], [42.0, 92.0], [43.0, 100.0], [42.0, 108.0], [36.0, 112.0]]),
        np.array([[46.0, 120.0], [49.0, 117.0], [49.0, 82.0], [46.0, 79.0]]),  # 8 ]
    ]


def test_tokenize_line_separates_words_from_symbols():
    assert tokenize_line("x<=3") == [Token("x", "word"), Token("≤", "symbol"), Token("3", "word")]
    assert tokenize_line("[x<=3]") == [
        Token("[", "symbol"),
        Token("x", "word"),
        Token("≤", "symbol"),
        Token("3", "word"),
        Token("]", "symbol"),
    ]
    assert tokenize_line("f(x) = x^2, 50%") == [
        Token("f", "word"),
        Token("(", "symbol"),
        Token("x", "word"),
        Token(")", "symbol"),
        Token("=", "symbol"),
        Token("x", "word"),
        Token("^", "symbol"),
        Token("2", "word"),
        Token("50", "word"),
        Token("%", "symbol"),
    ]
    # Words-only views keep working for callers that do not want symbols.
    assert tokenize_words("f(x)<=3 and 50%") == ["f", "x", "3", "and", "50"]


def test_symbol_tokens_receive_their_own_ink_and_stack_two_glyphs():
    assigned = assign_tokens(math_line(), tokenize_line("[x<=3]"))
    assert [(t.text, t.kind, sorted(ids)) for t, ids in assigned] == [
        ("[", "symbol", [0]),
        ("x", "word", [1, 2]),
        ("≤", "symbol", [3, 4, 5, 6]),
        ("3", "word", [7]),
        ("]", "symbol", [8]),
    ]


def test_brackets_are_not_glued_to_words_when_text_omits_them():
    assigned = assign_tokens(math_line(), tokenize_line("x<=3"))
    assert [(t.text, sorted(ids)) for t, ids in assigned] == [
        ("x", [1, 2]),
        ("≤", [3, 4, 5, 6]),
        ("3", [7]),
    ]


def test_math_delayed_crossbar_and_two_diagonal_variable():
    strokes = [
        np.array([[0, 0], [6, 16], [12, 0]]),
        np.array([[20, 4], [30, 14]]),
        np.array([[30, 4], [20, 14]]),
        np.array([[40, 5], [52, 5]]),
        np.array([[40, 10], [52, 10]]),
        np.array([[62, 2], [70, 16]]),
        np.array([[2, 6], [10, 6]]),
    ]
    groups = assign_tokens(strokes, tokenize_line("∀ x = y"))
    assert [(token.text, sorted(ids)) for token, ids in groups] == [
        ("∀", [0, 6]), ("x", [1, 2]), ("=", [3, 4]), ("y", [5]),
    ]
