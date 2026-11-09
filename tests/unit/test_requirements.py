import pytest
from pydantic import TypeAdapter, ValidationError

from app.llm.requirements import (
    Clarification,
    ExtractionResult,
    Requirements,
)

extraction_adapter = TypeAdapter(ExtractionResult)


def test_valid_requirements():
    requirements = Requirements(
        area="Bole",
        min_budget_etb=8_000_000,
        max_budget_etb=12_000_000,
        property_type="apartment",
        bedrooms=2,
        listing_type="sale",
        furnished=True,
    )

    assert requirements.area == "Bole"
    assert requirements.min_budget_etb == 8_000_000
    assert requirements.max_budget_etb == 12_000_000
    assert requirements.property_type == "apartment"
    assert requirements.bedrooms == 2
    assert requirements.listing_type == "sale"
    assert requirements.furnished is True


def test_missing_fields_remain_unknown():
    requirements = Requirements()

    assert requirements.model_dump() == {
        "area": None,
        "min_budget_etb": None,
        "max_budget_etb": None,
        "property_type": None,
        "bedrooms": None,
        "listing_type": None,
        "furnished": None,
    }


@pytest.mark.parametrize("field", ["min_budget_etb", "max_budget_etb"])
def test_negative_budget_is_rejected(field):
    with pytest.raises(ValidationError):
        Requirements(**{field: -1})


@pytest.mark.parametrize("field", ["min_budget_etb", "max_budget_etb"])
def test_zero_budget_is_rejected(field):
    with pytest.raises(ValidationError):
        Requirements(**{field: 0})


@pytest.mark.parametrize("value", [1.0, 1.5])
def test_float_budget_is_rejected(value):
    with pytest.raises(ValidationError):
        Requirements(min_budget_etb=value)


def test_minimum_budget_cannot_exceed_maximum_budget():
    with pytest.raises(ValidationError):
        Requirements(min_budget_etb=12_000_000, max_budget_etb=8_000_000)


@pytest.mark.parametrize("bedrooms", [-1, 11])
def test_bedrooms_outside_allowed_range_are_rejected(bedrooms):
    with pytest.raises(ValidationError):
        Requirements(bedrooms=bedrooms)


@pytest.mark.parametrize("bedrooms", [0, 10])
def test_bedroom_boundaries_are_valid(bedrooms):
    assert Requirements(bedrooms=bedrooms).bedrooms == bedrooms


def test_invalid_property_type_is_rejected():
    with pytest.raises(ValidationError):
        Requirements(property_type="office")


def test_invalid_listing_type_is_rejected():
    with pytest.raises(ValidationError):
        Requirements(listing_type="lease")


def test_valid_clarification():
    clarification = Clarification(question="Are you looking to buy or rent?")

    assert clarification.question == "Are you looking to buy or rent?"


def test_empty_clarification_question_is_rejected():
    with pytest.raises(ValidationError):
        Clarification(question="")


def test_unexpected_fields_are_rejected():
    with pytest.raises(ValidationError):
        Requirements(price_etb=8_000_000)


def test_extraction_result_distinguishes_requirements_and_clarification():
    requirements = extraction_adapter.validate_python(
        {"area": "Bole", "listing_type": "rent"}
    )
    clarification = extraction_adapter.validate_python(
        {"question": "Are you looking to buy or rent?"}
    )

    assert isinstance(requirements, Requirements)
    assert not isinstance(requirements, Clarification)
    assert isinstance(clarification, Clarification)
    assert not isinstance(clarification, Requirements)
