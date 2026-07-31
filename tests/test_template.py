import pytest

from fanout.errors import InputError
from fanout.template import placeholders, render


def test_substitutes_named_fields():
    assert render("Hello {name}!", {"name": "Ada"}) == "Hello Ada!"


def test_supports_dotted_paths():
    data = {"user": {"profile": {"city": "Paris"}}}
    assert render("City: {user.profile.city}", data) == "City: Paris"


def test_literal_json_braces_pass_through_untouched():
    # This is why the renderer is not str.format: prompts routinely contain
    # example JSON, and requiring {{ }} escaping there is a footgun.
    template = 'Return {"label": "x"} for {text}'
    assert render(template, {"text": "hi"}) == 'Return {"label": "x"} for hi'


def test_missing_field_is_an_error_not_an_empty_string():
    with pytest.raises(InputError) as excinfo:
        render("{a} {b}", {"a": 1})
    assert "b" in str(excinfo.value)


def test_missing_fields_are_all_reported_at_once():
    with pytest.raises(InputError) as excinfo:
        render("{a} {b} {c}", {})
    message = str(excinfo.value)
    assert "a" in message and "b" in message and "c" in message


def test_structured_values_serialize_with_stable_key_order():
    # Byte-stability matters: an unstable rendering inside a cached prefix
    # silently destroys the cache hit rate.
    first = render("{payload}", {"payload": {"b": 1, "a": 2}})
    second = render("{payload}", {"payload": {"a": 2, "b": 1}})
    assert first == second == '{"a": 2, "b": 1}'


def test_scalar_coercion():
    assert render("{n} {flag} {nothing}", {"n": 3, "flag": True, "nothing": None}) == "3 true "


def test_placeholders_are_listed_in_first_appearance_order():
    assert placeholders("{b} {a} {b} {c}") == ["b", "a", "c"]


def test_placeholders_ignores_non_identifier_braces():
    assert placeholders('{"key": 1} {real}') == ["real"]
