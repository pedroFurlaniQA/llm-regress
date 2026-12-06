from llm_regress import checks


def test_contains_all_reports_what_is_missing():
    result = checks.contains_all("Order ORD-1 arrived", ["ord-1", "ORD-2"])
    assert not result
    assert repr(result) == "FAIL contains_all: missing 'ORD-2'"


def test_contains_all_case_sensitive():
    assert not checks.contains_all("ord-1", ["ORD-1"], case=True)
    assert checks.contains_all("ORD-1", ["ORD-1"], case=True)


def test_contains_none():
    assert checks.contains_none("all good", ["refund"])
    assert repr(checks.contains_none("We will Refund you", ["refund"])) == "FAIL contains_none: found 'refund'"


def test_matches_and_max_words():
    assert checks.matches("ORD-48213", r"ORD-\d{5}")
    assert not checks.matches("no order", r"ORD-\d{5}")
    assert checks.max_words("one two three", 3)
    assert repr(checks.max_words("one two three", 2)) == "FAIL max_words: 3 words, limit is 2"


def test_valid_json_accepts_fenced_and_checks_keys():
    assert checks.valid_json('```json\n{"a": 1, "b": 2}\n```', required_keys=["a", "b"])
    assert repr(checks.valid_json('{"a": 1}', ["a", "b"])) == "FAIL valid_json: missing keys ['b']"
    assert not checks.valid_json("[1, 2]", ["a"])
    assert not checks.valid_json("not json")


def test_no_pii_finds_email_phone_and_card():
    assert not checks.no_pii("write to marta.lima@example.com")
    assert not checks.no_pii("call +55 11 91234-5678")
    assert not checks.no_pii("card 4111 1111 1111 1111")


def test_no_pii_ignores_order_numbers_prices_and_tracking_codes():
    text = "ORD-48213 cost $129.90, tracking 1Z999AA10123456784, due March 14"
    assert checks.no_pii(text), checks.no_pii(text)
