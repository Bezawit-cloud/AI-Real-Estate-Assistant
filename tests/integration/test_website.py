"""Integration checks for the public Homely AI website."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


class _PageStructureParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.internal_links: list[str] = []
        self.images: list[dict[str, str]] = []

    def handle_starttag(self, tag, attrs) -> None:
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.append(attributes["id"])
        if tag == "img":
            self.images.append(attributes)
        if tag == "a":
            href = attributes.get("href", "")
            if href.startswith("#") and len(href) > 1:
                self.internal_links.append(href[1:])


def test_website_root_serves_homely_ai_landing_page():
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    html = response.text
    assert '<html lang="en">' in html
    assert 'name="viewport"' in html
    assert "<title>Homely AI" in html
    assert "A better way" in html
    assert "Find your place. Start with a conversation." in html


def test_website_contains_required_sections_and_chat_copy():
    html = client.get("/").text

    for expected in [
        "INTRODUCING HOMELY AI",
        "A better way",
        "next <span class=\"hero-highlight\">home.</span>",
        "Sample conversation",
        "Not a live listing",
        "Let's find a place that feels like yours.",
        "Homely AI Assistant",
        "Ready to help",
        "Hello! I'm Homely AI. Tell me a little about the home you're looking for, and I'll help you explore available properties.",
        "Find me a two-bedroom apartment in Bole.",
        "I'm looking for a furnished apartment.",
        "Show me properties within my budget.",
        "I want to arrange a viewing.",
        "More than property search.",
        "Smart Property Discovery",
        "Personalized Preferences",
        "Property Information",
        "Viewing &amp; Human Assistance",
        "Finding your next home starts with a conversation.",
        "AI assistance, with transparency.",
        "The current demo uses synthetic property data.",
        "Viewing requests are requests, not confirmed appointments.",
        "Find your place. Start with a conversation.",
        "Your Intelligent Real Estate Assistant.",
        "Built to make finding a home feel simpler.",
    ]:
        assert expected in html


def test_website_references_only_existing_local_static_assets():
    html = client.get("/").text
    references = set(
        re.findall(r'(?:src|href)="(/static/[^"]+)"', html)
    )

    assert "/static/styles.css" in references
    assert "/static/app.js" in references
    assert "/static/assets/favicon.svg" in references
    assert "/static/assets/homely-mark.svg" in references
    assert "/static/assets/homely-mark-light.svg" in references

    for reference in references:
        response = client.get(reference)
        assert response.status_code == 200, reference


def test_static_assets_load_with_expected_content_types():
    css = client.get("/static/styles.css")
    script = client.get("/static/app.js")
    mark = client.get("/static/assets/homely-mark.svg")

    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")
    assert "scroll-behavior: smooth" in css.text
    assert "prefers-reduced-motion" in css.text

    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert '"/api/chat/message"' in script.text
    assert 'credentials: "same-origin"' in script.text

    assert mark.status_code == 200
    assert mark.headers["content-type"].startswith("image/svg+xml")


def test_chat_frontend_uses_the_real_api_without_fake_replies():
    script = client.get("/static/app.js").text
    html = client.get("/").text

    assert "fetch(CHAT_ENDPOINT" in script
    assert "credentials: \"same-origin\"" in script
    assert "Enter" in script
    assert "requestReply" in script
    assert "retry" in script.lower()
    # The only fixed assistant text is the initial greeting rendered in HTML.
    assert "Hello! I'm Homely AI." in html
    assert "Hello! I'm Homely AI." not in script


def test_mobile_navigation_markup_and_controls_exist():
    html = client.get("/").text

    assert 'id="nav-toggle"' in html
    assert 'aria-controls="primary-navigation"' in html
    assert 'aria-expanded="false"' in html
    assert 'id="primary-navigation"' in html
    assert 'href="#how-it-works"' in html
    assert 'href="#capabilities"' in html
    assert 'href="#about"' in html
    assert 'href="#assistant"' in html


def test_page_ids_are_unique_and_internal_links_resolve():
    parser = _PageStructureParser()
    parser.feed(client.get("/").text)

    assert len(parser.ids) == len(set(parser.ids))
    assert parser.internal_links
    assert set(parser.internal_links).issubset(set(parser.ids))
    assert {"assistant", "how-it-works", "capabilities", "about"}.issubset(
        set(parser.ids)
    )


def test_website_uses_optimized_property_photography_with_fallbacks():
    parser = _PageStructureParser()
    parser.feed(client.get("/").text)

    external_photos = [
        image
        for image in parser.images
        if image.get("src", "").startswith("https://images.unsplash.com/")
    ]
    unique_photos = {
        image["src"].split("?")[0] for image in external_photos
    }

    assert len(unique_photos) >= 6
    assert all("alt" in image for image in parser.images)
    assert all(
        image.get("onerror") == "homelyImageFallback(this)"
        for image in external_photos
    )
    assert any(
        image.get("fetchpriority") == "high" for image in external_photos
    )
    assert sum(
        1 for image in external_photos if image.get("loading") == "lazy"
    ) >= 5
    assert all(
        "auto=format" in image["src"] and "fit=crop" in image["src"]
        for image in external_photos
    )

    # Every non-decorative content photograph has meaningful alternative text.
    content_photos = [
        image
        for image in external_photos
        if image.get("fetchpriority") != "high"
        and "preview-property-photo" not in image.get("class", "")
    ]
    assert len(content_photos) >= 5
    assert all(image.get("alt", "").strip() for image in content_photos)

    fallback = client.get("/static/assets/photo-fallback.svg")
    assert fallback.status_code == 200
    assert fallback.headers["content-type"].startswith("image/svg+xml")


def test_website_styles_are_responsive_and_support_image_fallbacks():
    css = client.get("/static/styles.css").text
    html = client.get("/").text

    assert "homelyImageFallback" in html
    assert '"/static/assets/photo-fallback.svg"' in html
    assert ".img-fallback" in css
    assert "aspect-ratio" in css
    assert "@media (max-width: 940px)" in css
    assert "@media (max-width: 620px)" in css
    assert "object-fit: cover" in css
    assert "loading=\"lazy\"" in html
