"""Idempotent synthetic seed data for the Week 1 property inventory.

There is no seed-key column in the approved schema, so each synthetic property
carries a stable code such as ``SYNTH-001`` in its title. A rerun finds that
title instead of inserting the same listing again.
"""

from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Area, AreaAlias, Property

SEED_CODE_PREFIX = "SYNTH-"


@dataclass(frozen=True)
class AreaSeed:
    name: str
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class PropertySeed:
    code: str
    area: str
    title: str
    listing_type: str
    property_type: str
    price_etb: int
    price_period: str
    size_sqm: int
    status: str
    description: str
    bedrooms: int | None = None
    bathrooms: int | None = None
    furnished: bool | None = None
    amenities: tuple[str, ...] | None = None


@dataclass(frozen=True)
class SeedResult:
    areas_created: int
    aliases_created: int
    properties_created: int


AREA_SEEDS = (
    AreaSeed("Bole", ("bole sub-city", "ቦሌ")),
    AreaSeed("Kirkos", ("cherkos", "kirkos sub-city", "ኪርኮስ")),
    AreaSeed("Arada", ("arada sub-city", "አራዳ")),
    AreaSeed("Gulele", ("gullele", "gulele sub-city", "ጉለሌ")),
    AreaSeed("Yeka", ("yeka sub-city", "የካ")),
    AreaSeed(
        "Nifas Silk-Lafto",
        ("nifas silk lafto", "nifas silk-lafto sub-city", "ንፋስ ስልክ ላፍቶ"),
    ),
    AreaSeed(
        "Kolfe Keranio",
        ("kolfe keranyo", "kolfe keranio sub-city", "ኮልፌ ቀራንዮ"),
    ),
    AreaSeed(
        "Akaki Kaliti",
        ("akaki kality", "akaki kaliti sub-city", "አካኪ ካሊቲ"),
    ),
    AreaSeed("Lemi Kura", ("lemi kura sub-city", "ለሚ ኩራ")),
    AreaSeed("Addis Ketema", ("addis ketema sub-city", "አዲስ ከተማ")),
)


PROPERTY_SEEDS = (
    PropertySeed(
        code="SYNTH-001",
        area="Bole",
        title="2-bedroom apartment with balcony",
        listing_type="rent",
        property_type="apartment",
        price_etb=55_000,
        price_period="month",
        size_sqm=95,
        status="available",
        description=(
            "A bright two-bedroom apartment with a small balcony, shared gym, "
            "and backup water."
        ),
        bedrooms=2,
        bathrooms=2,
        furnished=True,
        amenities=("elevator", "gym", "parking", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-002",
        area="Bole",
        title="3-bedroom apartment with open kitchen",
        listing_type="sale",
        property_type="apartment",
        price_etb=18_500_000,
        price_period="total",
        size_sqm=135,
        status="available",
        description=(
            "A spacious three-bedroom apartment with an open kitchen and a "
            "city-view balcony."
        ),
        bedrooms=3,
        bathrooms=2,
        furnished=False,
        amenities=("balcony", "covered parking", "elevator", "security"),
    ),
    PropertySeed(
        code="SYNTH-003",
        area="Bole",
        title="4-bedroom family house with garden",
        listing_type="sale",
        property_type="house",
        price_etb=42_000_000,
        price_period="total",
        size_sqm=320,
        status="reserved",
        description=(
            "A four-bedroom family house with a private garden, staff room, "
            "and solar water heater."
        ),
        bedrooms=4,
        bathrooms=4,
        furnished=True,
        amenities=(
            "garden",
            "parking",
            "solar water heater",
            "staff room",
            "water tank",
        ),
    ),
    PropertySeed(
        code="SYNTH-004",
        area="Bole",
        title="Street-front commercial office",
        listing_type="rent",
        property_type="commercial",
        price_etb=2_160_000,
        price_period="year",
        size_sqm=210,
        status="available",
        description=(
            "A street-front commercial space suitable for a small office or "
            "showroom, with secure parking."
        ),
        bathrooms=2,
        furnished=False,
        amenities=("street frontage", "parking", "security", "backup generator"),
    ),
    PropertySeed(
        code="SYNTH-005",
        area="Bole",
        title="Fenced corner land plot",
        listing_type="sale",
        property_type="land",
        price_etb=32_000_000,
        price_period="total",
        size_sqm=600,
        status="available",
        description=(
            "A fenced corner plot with road access, a water line, and "
            "electricity nearby."
        ),
        amenities=("fenced", "access road", "electricity nearby", "water line"),
    ),
    PropertySeed(
        code="SYNTH-006",
        area="Kirkos",
        title="1-bedroom apartment with secure entry",
        listing_type="rent",
        property_type="apartment",
        price_etb=38_000,
        price_period="month",
        size_sqm=60,
        status="available",
        description=(
            "A compact one-bedroom apartment with secure entry and a shared "
            "water tank."
        ),
        bedrooms=1,
        bathrooms=1,
        furnished=True,
        amenities=("elevator", "parking", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-007",
        area="Kirkos",
        title="2-bedroom apartment with covered parking",
        listing_type="sale",
        property_type="apartment",
        price_etb=12_800_000,
        price_period="total",
        size_sqm=105,
        status="available",
        description=(
            "A two-bedroom apartment with covered parking and a small balcony."
        ),
        bedrooms=2,
        bathrooms=2,
        furnished=False,
        amenities=("covered parking", "elevator", "security", "balcony"),
    ),
    PropertySeed(
        code="SYNTH-008",
        area="Kirkos",
        title="Small commercial showroom",
        listing_type="rent",
        property_type="commercial",
        price_etb=95_000,
        price_period="month",
        size_sqm=120,
        status="available",
        description=(
            "A small commercial showroom with street frontage and customer "
            "parking."
        ),
        bathrooms=1,
        furnished=False,
        amenities=("street frontage", "parking", "security"),
    ),
    PropertySeed(
        code="SYNTH-009",
        area="Kirkos",
        title="3-bedroom house with private garden",
        listing_type="sale",
        property_type="house",
        price_etb=28_000_000,
        price_period="total",
        size_sqm=240,
        status="sold",
        description=(
            "A three-bedroom house with a private garden and a separate staff "
            "room."
        ),
        bedrooms=3,
        bathrooms=3,
        furnished=True,
        amenities=("garden", "parking", "water tank", "staff room"),
    ),
    PropertySeed(
        code="SYNTH-010",
        area="Kirkos",
        title="Residential land plot with road access",
        listing_type="sale",
        property_type="land",
        price_etb=18_000_000,
        price_period="total",
        size_sqm=400,
        status="reserved",
        description=(
            "A residential land plot with road access and a compact "
            "rectangular shape."
        ),
        amenities=(),
    ),
    PropertySeed(
        code="SYNTH-011",
        area="Arada",
        title="1-bedroom apartment with natural light",
        listing_type="rent",
        property_type="apartment",
        price_etb=30_000,
        price_period="month",
        size_sqm=55,
        status="available",
        description=(
            "A one-bedroom apartment with natural light and a shared courtyard."
        ),
        bedrooms=1,
        bathrooms=1,
        furnished=False,
        amenities=("security", "water tank", "shared courtyard"),
    ),
    PropertySeed(
        code="SYNTH-012",
        area="Arada",
        title="Compact commercial office",
        listing_type="rent",
        property_type="commercial",
        price_etb=70_000,
        price_period="month",
        size_sqm=90,
        status="available",
        description=(
            "A compact commercial office with a small reception area and "
            "secure parking."
        ),
        bathrooms=1,
        furnished=False,
        amenities=("parking", "security", "backup generator"),
    ),
    PropertySeed(
        code="SYNTH-013",
        area="Arada",
        title="2-bedroom apartment with shared courtyard",
        listing_type="sale",
        property_type="apartment",
        price_etb=9_500_000,
        price_period="total",
        size_sqm=85,
        status="available",
        description=(
            "A two-bedroom apartment with a practical layout and a shared "
            "water tank."
        ),
        bedrooms=2,
        bathrooms=1,
        furnished=False,
        amenities=("elevator", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-014",
        area="Arada",
        title="3-bedroom house with private entrance",
        listing_type="sale",
        property_type="house",
        price_etb=22_000_000,
        price_period="total",
        size_sqm=180,
        status="available",
        description=(
            "A three-bedroom house with a private entrance and a small garden."
        ),
        bedrooms=3,
        bathrooms=2,
        furnished=True,
        amenities=("garden", "parking", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-015",
        area="Arada",
        title="Level land plot for a family home",
        listing_type="sale",
        property_type="land",
        price_etb=14_000_000,
        price_period="total",
        size_sqm=300,
        status="available",
        description="A level land plot suitable for a small family home.",
    ),
    PropertySeed(
        code="SYNTH-016",
        area="Gulele",
        title="3-bedroom house with garden and parking",
        listing_type="rent",
        property_type="house",
        price_etb=65_000,
        price_period="month",
        size_sqm=200,
        status="available",
        description=(
            "A three-bedroom house with a garden, parking, and a backup water "
            "tank."
        ),
        bedrooms=3,
        bathrooms=2,
        furnished=True,
        amenities=("garden", "parking", "water tank", "security"),
    ),
    PropertySeed(
        code="SYNTH-017",
        area="Gulele",
        title="2-bedroom apartment with sunny balcony",
        listing_type="rent",
        property_type="apartment",
        price_etb=28_000,
        price_period="month",
        size_sqm=75,
        status="available",
        description=(
            "A two-bedroom apartment with a sunny balcony and secure entry."
        ),
        bedrooms=2,
        bathrooms=1,
        furnished=False,
        amenities=("balcony", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-018",
        area="Gulele",
        title="Sloped land plot with access road",
        listing_type="sale",
        property_type="land",
        price_etb=16_500_000,
        price_period="total",
        size_sqm=500,
        status="available",
        description=(
            "A sloped land plot with road access and a water line at the "
            "boundary."
        ),
        amenities=("fenced", "access road", "water line"),
    ),
    PropertySeed(
        code="SYNTH-019",
        area="Gulele",
        title="4-bedroom house with fenced yard",
        listing_type="sale",
        property_type="house",
        price_etb=26_000_000,
        price_period="total",
        size_sqm=260,
        status="available",
        description=(
            "A four-bedroom house with a fenced yard and a separate staff room."
        ),
        bedrooms=4,
        bathrooms=3,
        furnished=False,
        amenities=("garden", "parking", "staff room", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-020",
        area="Gulele",
        title="Workshop and storage commercial unit",
        listing_type="rent",
        property_type="commercial",
        price_etb=60_000,
        price_period="month",
        size_sqm=100,
        status="rented",
        description=(
            "A workshop and storage commercial unit with a small office area."
        ),
        bathrooms=1,
        furnished=False,
        amenities=("parking", "security", "storage"),
    ),
    PropertySeed(
        code="SYNTH-021",
        area="Yeka",
        title="3-bedroom apartment with city view",
        listing_type="sale",
        property_type="apartment",
        price_etb=14_000_000,
        price_period="total",
        size_sqm=120,
        status="available",
        description=(
            "A three-bedroom apartment with a city view and covered parking."
        ),
        bedrooms=3,
        bathrooms=2,
        furnished=False,
        amenities=("elevator", "parking", "security", "city view"),
    ),
    PropertySeed(
        code="SYNTH-022",
        area="Yeka",
        title="5-bedroom house with large garden",
        listing_type="sale",
        property_type="house",
        price_etb=35_000_000,
        price_period="total",
        size_sqm=380,
        status="available",
        description=(
            "A five-bedroom house with a large garden and a solar water heater."
        ),
        bedrooms=5,
        bathrooms=4,
        furnished=True,
        amenities=(
            "large garden",
            "parking",
            "solar water heater",
            "staff room",
            "water tank",
        ),
    ),
    PropertySeed(
        code="SYNTH-023",
        area="Yeka",
        title="Corner land plot with utilities nearby",
        listing_type="sale",
        property_type="land",
        price_etb=20_000_000,
        price_period="total",
        size_sqm=700,
        status="reserved",
        description=(
            "A corner land plot with utilities nearby and good road access."
        ),
        amenities=("corner plot", "access road", "electricity nearby"),
    ),
    PropertySeed(
        code="SYNTH-024",
        area="Yeka",
        title="2-bedroom apartment with gym access",
        listing_type="rent",
        property_type="apartment",
        price_etb=42_000,
        price_period="month",
        size_sqm=90,
        status="available",
        description=(
            "A two-bedroom apartment with gym access and a secure parking "
            "space."
        ),
        bedrooms=2,
        bathrooms=2,
        furnished=True,
        amenities=("gym", "elevator", "parking", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-025",
        area="Yeka",
        title="Commercial floor near a main road",
        listing_type="rent",
        property_type="commercial",
        price_etb=1_320_000,
        price_period="year",
        size_sqm=150,
        status="available",
        description=(
            "A commercial floor near a main road with parking and a loading "
            "area."
        ),
        bathrooms=2,
        furnished=False,
        amenities=("parking", "security", "backup generator", "loading area"),
    ),
    PropertySeed(
        code="SYNTH-026",
        area="Nifas Silk-Lafto",
        title="4-bedroom house with covered parking",
        listing_type="sale",
        property_type="house",
        price_etb=30_000_000,
        price_period="total",
        size_sqm=300,
        status="available",
        description=(
            "A four-bedroom house with a private garden and covered parking."
        ),
        bedrooms=4,
        bathrooms=3,
        furnished=False,
        amenities=("garden", "parking", "water tank", "security"),
    ),
    PropertySeed(
        code="SYNTH-027",
        area="Nifas Silk-Lafto",
        title="2-bedroom apartment with balcony and water tank",
        listing_type="rent",
        property_type="apartment",
        price_etb=35_000,
        price_period="month",
        size_sqm=80,
        status="available",
        description=(
            "A two-bedroom apartment with a balcony and a shared water tank."
        ),
        bedrooms=2,
        bathrooms=1,
        furnished=True,
        amenities=("balcony", "elevator", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-028",
        area="Nifas Silk-Lafto",
        title="Land plot suitable for a small compound",
        listing_type="sale",
        property_type="land",
        price_etb=24_000_000,
        price_period="total",
        size_sqm=800,
        status="available",
        description=(
            "A land plot suitable for a small compound, with road access and "
            "a water line."
        ),
        amenities=("corner plot", "access road", "water line"),
    ),
    PropertySeed(
        code="SYNTH-029",
        area="Nifas Silk-Lafto",
        title="Office suite with meeting room",
        listing_type="rent",
        property_type="commercial",
        price_etb=85_000,
        price_period="month",
        size_sqm=140,
        status="available",
        description=(
            "An office suite with a meeting room, storage space, and customer "
            "parking."
        ),
        bathrooms=1,
        furnished=False,
        amenities=("street frontage", "parking", "security", "storage"),
    ),
    PropertySeed(
        code="SYNTH-030",
        area="Nifas Silk-Lafto",
        title="2-bedroom apartment with elevator",
        listing_type="sale",
        property_type="apartment",
        price_etb=11_500_000,
        price_period="total",
        size_sqm=100,
        status="sold",
        description=(
            "A two-bedroom apartment with an elevator and secure parking."
        ),
        bedrooms=2,
        bathrooms=2,
        furnished=False,
        amenities=("elevator", "parking", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-031",
        area="Kolfe Keranio",
        title="3-bedroom house with fenced yard",
        listing_type="rent",
        property_type="house",
        price_etb=45_000,
        price_period="month",
        size_sqm=170,
        status="available",
        description=(
            "A three-bedroom house with a fenced yard and a water tank."
        ),
        bedrooms=3,
        bathrooms=2,
        furnished=False,
        amenities=("garden", "parking", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-032",
        area="Kolfe Keranio",
        title="Flat land plot with water line",
        listing_type="sale",
        property_type="land",
        price_etb=12_000_000,
        price_period="total",
        size_sqm=450,
        status="available",
        description=(
            "A flat land plot with a water line and electricity nearby."
        ),
        amenities=("access road", "water line", "electricity nearby"),
    ),
    PropertySeed(
        code="SYNTH-033",
        area="Kolfe Keranio",
        title="2-bedroom apartment with secure entry",
        listing_type="sale",
        property_type="apartment",
        price_etb=8_500_000,
        price_period="total",
        size_sqm=78,
        status="available",
        description=(
            "A two-bedroom apartment with a simple layout and secure entry."
        ),
        bedrooms=2,
        bathrooms=1,
        furnished=False,
        amenities=("elevator", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-034",
        area="Kolfe Keranio",
        title="Retail unit with street frontage",
        listing_type="rent",
        property_type="commercial",
        price_etb=55_000,
        price_period="month",
        size_sqm=85,
        status="available",
        description=(
            "A retail unit with street frontage and a small storage area."
        ),
        bathrooms=1,
        furnished=False,
        amenities=("street frontage", "parking", "security"),
    ),
    PropertySeed(
        code="SYNTH-035",
        area="Kolfe Keranio",
        title="4-bedroom house with solar water heater",
        listing_type="sale",
        property_type="house",
        price_etb=24_500_000,
        price_period="total",
        size_sqm=280,
        status="reserved",
        description=(
            "A four-bedroom house with a private garden and a solar water "
            "heater."
        ),
        bedrooms=4,
        bathrooms=3,
        furnished=True,
        amenities=("garden", "parking", "solar water heater", "staff room"),
    ),
    PropertySeed(
        code="SYNTH-036",
        area="Akaki Kaliti",
        title="Large land plot with road access",
        listing_type="sale",
        property_type="land",
        price_etb=9_000_000,
        price_period="total",
        size_sqm=1_000,
        status="available",
        description=(
            "A large land plot with road access and room for a future compound."
        ),
    ),
    PropertySeed(
        code="SYNTH-037",
        area="Akaki Kaliti",
        title="3-bedroom house with separate parking area",
        listing_type="sale",
        property_type="house",
        price_etb=19_000_000,
        price_period="total",
        size_sqm=210,
        status="available",
        description=(
            "A three-bedroom house with a garden and a separate parking area."
        ),
        bedrooms=3,
        bathrooms=2,
        furnished=False,
        amenities=("garden", "parking", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-038",
        area="Akaki Kaliti",
        title="Warehouse-style commercial unit",
        listing_type="rent",
        property_type="commercial",
        price_etb=110_000,
        price_period="month",
        size_sqm=220,
        status="available",
        description=(
            "A warehouse-style commercial unit with parking and a loading area."
        ),
        bathrooms=1,
        furnished=False,
        amenities=("parking", "security", "storage", "loading area"),
    ),
    PropertySeed(
        code="SYNTH-039",
        area="Akaki Kaliti",
        title="1-bedroom apartment with shared courtyard",
        listing_type="rent",
        property_type="apartment",
        price_etb=22_000,
        price_period="month",
        size_sqm=50,
        status="rented",
        description=(
            "A one-bedroom apartment with secure entry and a shared courtyard."
        ),
        bedrooms=1,
        bathrooms=1,
        furnished=False,
        amenities=("security", "water tank", "shared courtyard"),
    ),
    PropertySeed(
        code="SYNTH-040",
        area="Akaki Kaliti",
        title="Corner land plot with electricity nearby",
        listing_type="sale",
        property_type="land",
        price_etb=15_000_000,
        price_period="total",
        size_sqm=650,
        status="available",
        description=(
            "A corner land plot with electricity nearby and easy road access."
        ),
        amenities=("corner plot", "access road", "electricity nearby"),
    ),
    PropertySeed(
        code="SYNTH-041",
        area="Lemi Kura",
        title="Land plot in a growing residential area",
        listing_type="sale",
        property_type="land",
        price_etb=11_000_000,
        price_period="total",
        size_sqm=750,
        status="available",
        description=(
            "A land plot in a growing residential area with road access."
        ),
        amenities=(),
    ),
    PropertySeed(
        code="SYNTH-042",
        area="Lemi Kura",
        title="4-bedroom house with private courtyard",
        listing_type="sale",
        property_type="house",
        price_etb=21_000_000,
        price_period="total",
        size_sqm=250,
        status="available",
        description=(
            "A four-bedroom house with a private courtyard and a staff room."
        ),
        bedrooms=4,
        bathrooms=3,
        furnished=False,
        amenities=("garden", "parking", "water tank", "staff room"),
    ),
    PropertySeed(
        code="SYNTH-043",
        area="Lemi Kura",
        title="2-bedroom apartment with backup water",
        listing_type="rent",
        property_type="apartment",
        price_etb=26_000,
        price_period="month",
        size_sqm=70,
        status="available",
        description=(
            "A two-bedroom apartment with a balcony and backup water."
        ),
        bedrooms=2,
        bathrooms=1,
        furnished=True,
        amenities=("balcony", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-044",
        area="Lemi Kura",
        title="Commercial office with parking and generator",
        listing_type="rent",
        property_type="commercial",
        price_etb=65_000,
        price_period="month",
        size_sqm=160,
        status="available",
        description=(
            "A commercial office with parking, an elevator, and a backup "
            "generator."
        ),
        bathrooms=2,
        furnished=False,
        amenities=("parking", "security", "backup generator", "elevator"),
    ),
    PropertySeed(
        code="SYNTH-045",
        area="Lemi Kura",
        title="2-bedroom apartment with open balcony",
        listing_type="sale",
        property_type="apartment",
        price_etb=10_000_000,
        price_period="total",
        size_sqm=92,
        status="available",
        description=(
            "A two-bedroom apartment with an open balcony and covered parking."
        ),
        bedrooms=2,
        bathrooms=2,
        furnished=False,
        amenities=("elevator", "parking", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-046",
        area="Addis Ketema",
        title="Ground-floor commercial shop",
        listing_type="rent",
        property_type="commercial",
        price_etb=75_000,
        price_period="month",
        size_sqm=130,
        status="available",
        description=(
            "A ground-floor commercial shop with street frontage and secure "
            "parking."
        ),
        bathrooms=1,
        furnished=False,
        amenities=("street frontage", "parking", "security"),
    ),
    PropertySeed(
        code="SYNTH-047",
        area="Addis Ketema",
        title="1-bedroom apartment with shared garden",
        listing_type="rent",
        property_type="apartment",
        price_etb=24_000,
        price_period="month",
        size_sqm=48,
        status="available",
        description=(
            "A one-bedroom apartment with a shared garden and secure entry."
        ),
        bedrooms=1,
        bathrooms=1,
        furnished=False,
        amenities=("security", "water tank", "shared garden"),
    ),
    PropertySeed(
        code="SYNTH-048",
        area="Addis Ketema",
        title="2-bedroom apartment with natural light",
        listing_type="sale",
        property_type="apartment",
        price_etb=7_500_000,
        price_period="total",
        size_sqm=80,
        status="reserved",
        description=(
            "A two-bedroom apartment with natural light and a shared water tank."
        ),
        bedrooms=2,
        bathrooms=1,
        furnished=False,
        amenities=("elevator", "security", "water tank"),
    ),
    PropertySeed(
        code="SYNTH-049",
        area="Addis Ketema",
        title="Commercial building with multiple rooms",
        listing_type="sale",
        property_type="commercial",
        price_etb=45_000_000,
        price_period="total",
        size_sqm=300,
        status="available",
        description=(
            "A commercial building with multiple rooms, parking, and a backup "
            "generator."
        ),
        bathrooms=3,
        furnished=False,
        amenities=(
            "parking",
            "security",
            "backup generator",
            "elevator",
            "multiple rooms",
        ),
    ),
    PropertySeed(
        code="SYNTH-050",
        area="Addis Ketema",
        title="3-bedroom house with garden and separate parking",
        listing_type="sale",
        property_type="house",
        price_etb=18_000_000,
        price_period="total",
        size_sqm=190,
        status="sold",
        description=(
            "A three-bedroom house with a garden and a separate parking area."
        ),
        bedrooms=3,
        bathrooms=2,
        furnished=True,
        amenities=("garden", "parking", "water tank"),
    ),
)


def _property_title(seed: PropertySeed) -> str:
    return f"{seed.code} | {seed.title}"


def _get_or_create_area(session: Session, seed: AreaSeed) -> tuple[Area, int]:
    area = session.scalar(
        select(Area).where(func.lower(Area.name) == seed.name.lower())
    )
    if area is not None:
        return area, 0

    area = Area(name=seed.name)
    session.add(area)
    session.flush()  # The aliases and properties need the generated id.
    return area, 1


def _create_missing_aliases(session: Session, area: Area, seed: AreaSeed) -> int:
    created = 0
    for alias in seed.aliases:
        normalized = alias.strip().lower()
        existing = session.scalar(select(AreaAlias).where(AreaAlias.alias == normalized))
        if existing is None:
            session.add(AreaAlias(alias=normalized, area_id=area.id))
            created += 1
        elif existing.area_id != area.id:
            raise ValueError(
                f"Alias {normalized!r} belongs to area {existing.area_id}, "
                f"not to {area.name!r}."
            )
    return created


def _create_missing_properties(
    session: Session, areas_by_name: dict[str, Area]
) -> int:
    created = 0
    for seed in PROPERTY_SEEDS:
        title = _property_title(seed)
        existing = session.scalar(
            select(Property).where(Property.title.startswith(f"{seed.code} | "))
        )
        if existing is not None:
            if not existing.is_synthetic:
                raise ValueError(
                    f"{seed.code} exists but is not marked synthetic; refusing to "
                    "overwrite or duplicate it."
                )
            continue

        property_row = Property(
            title=title,
            listing_type=seed.listing_type,
            property_type=seed.property_type,
            area_id=areas_by_name[seed.area].id,
            address_text=f"Fictional address {seed.code}, {seed.area}",
            price_etb=seed.price_etb,
            price_period=seed.price_period,
            bedrooms=seed.bedrooms,
            bathrooms=seed.bathrooms,
            size_sqm=Decimal(seed.size_sqm),
            furnished=seed.furnished,
            amenities=(
                list(seed.amenities) if seed.amenities is not None else None
            ),
            description=(
                f"{seed.code}. Fictional listing for demonstration only. "
                f"{seed.description}"
            ),
            status=seed.status,
            is_synthetic=True,
        )
        session.add(property_row)
        created += 1
    return created


def seed_database(session: Session) -> SeedResult:
    """Insert missing synthetic rows and leave existing rows untouched.

    The caller owns the transaction. The CLI commits; tests can roll back.
    """
    areas_by_name: dict[str, Area] = {}
    areas_created = 0
    aliases_created = 0

    for area_seed in AREA_SEEDS:
        area, created = _get_or_create_area(session, area_seed)
        areas_by_name[area_seed.name] = area
        areas_created += created
        aliases_created += _create_missing_aliases(session, area, area_seed)

    properties_created = _create_missing_properties(session, areas_by_name)
    session.flush()

    return SeedResult(
        areas_created=areas_created,
        aliases_created=aliases_created,
        properties_created=properties_created,
    )
