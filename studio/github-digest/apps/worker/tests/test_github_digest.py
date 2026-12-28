"""Unit tests for the github-digest workflow's pure logic and activity wiring.

Connector and model calls are faked: these tests never touch the network.
"""

import json

import pytest

from worker.workflows import github_digest as gd


class FakeConnectorClient:
    def __init__(self, responses: dict) -> None:
        self.responses = responses
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, tool_name: str, arguments: dict) -> dict:
        self.calls.append((tool_name, arguments))
        response = self.responses[tool_name]
        if callable(response):
            response = response(arguments)
        text = response if isinstance(response, str) else json.dumps(response)
        return {"content": [{"type": "text", "text": text}]}


def make_pr(number: int, **overrides) -> gd.PrData:
    data = {
        "number": number,
        "title": f"PR {number}",
        "url": f"https://github.com/o/r/pull/{number}",
        "author": "alice",
        "body": "Some changes",
        "summary": f"Summary {number}",
    }
    data.update(overrides)
    return gd.PrData(**data)


def test_tool_items_accepts_all_connector_shapes() -> None:
    def result(payload) -> dict:
        return {"content": [{"type": "text", "text": json.dumps(payload)}]}

    assert gd._tool_items(result([1, 2])) == [1, 2]
    assert gd._tool_items(result({"items": [1]})) == [1]
    assert gd._tool_items(result({"result": [2]})) == [2]
    assert gd._tool_items(result({"total_count": 0})) == []


def test_to_pr_maps_fields_and_defaults() -> None:
    pr = gd._to_pr(
        {
            "number": 7,
            "title": "Add feature",
            "html_url": "https://github.com/o/r/pull/7",
            "user": {"login": "bob"},
            "body": "Details",
        }
    )
    assert pr.number == 7
    assert pr.author == "bob"
    assert pr.body == "Details"

    sparse = gd._to_pr({"number": 8})
    assert sparse.title == ""
    assert sparse.author == ""
    assert sparse.body == ""


def test_build_message_links_summaries_and_empty_sections() -> None:
    message = gd._build_message("o/r", "2026-01-01", [make_pr(1)], [])
    assert "*GitHub digest: o/r*" in message
    assert "_Merged since 2026-01-01_" in message
    assert "• <https://github.com/o/r/pull/1|#1 PR 1> — Summary 1" in message
    assert "*Awaiting review (0)*" in message
    assert "_No PRs waiting on review._" in message


def test_build_message_caps_items_per_section() -> None:
    prs = [make_pr(n) for n in range(1, gd.MAX_MESSAGE_ITEMS + 3)]
    message = gd._build_message("o/r", "2026-01-01", prs, [])
    assert f"_… and 2 more in the workflow result_" in message
    assert f"#{gd.MAX_MESSAGE_ITEMS + 1} " not in message


# Activities with a Depends()-injected client only run inside a worker context, so these
# tests exercise the plain helper functions the activities delegate to, with a fake client.


@pytest.mark.asyncio
async def test_fetch_merged_prs_queries_and_parses() -> None:
    client = FakeConnectorClient(
        {
            "search_pull_requests": {
                "total_count": 1,
                "items": [
                    {
                        "number": 3,
                        "title": "Merged PR",
                        "html_url": "https://github.com/o/r/pull/3",
                        "user": {"login": "carol"},
                        "body": "Body",
                    }
                ],
            }
        }
    )
    prs = await gd._fetch_merged_prs("o", "r", "2026-01-01", client)
    assert [pr.number for pr in prs] == [3]
    assert prs[0].author == "carol"
    tool, arguments = client.calls[0]
    assert tool == "search_pull_requests"
    assert arguments["query"] == "is:merged merged:>=2026-01-01"


@pytest.mark.asyncio
async def test_fetch_prs_awaiting_review_keeps_requested_or_unreviewed() -> None:
    open_prs = [
        {"number": 1, "title": "A", "requested_reviewers": ["bob"]},
        {"number": 2, "title": "B"},
        {"number": 3, "title": "C"},
    ]

    def reviews(arguments: dict) -> list:
        return [{"id": 9, "state": "APPROVED"}] if arguments["pullNumber"] == 3 else []

    client = FakeConnectorClient(
        {"list_pull_requests": open_prs, "pull_request_read": reviews}
    )
    awaiting = await gd._fetch_prs_awaiting_review("o", "r", client)
    assert [pr.number for pr in awaiting] == [1, 2]
    review_calls = [c for c in client.calls if c[0] == "pull_request_read"]
    assert len(review_calls) == 3


@pytest.mark.asyncio
async def test_summarize_prs_maps_by_number_and_falls_back_to_title(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_parse(model: type, request: object) -> gd.SummaryList:
        return gd.SummaryList(items=[gd.SummaryItem(number=1, summary="One line")])

    monkeypatch.setattr(gd, "chat_parse_to_model", fake_parse)
    prs = [make_pr(1, summary=""), make_pr(2, summary="")]
    result = await gd.summarize_prs("merged", prs)
    assert result[0].summary == "One line"
    assert result[1].summary == "PR 2"


@pytest.mark.asyncio
async def test_summarize_prs_empty_section_skips_model() -> None:
    assert await gd.summarize_prs("merged", []) == []


# The Slack connector returns markdown with literal "\\n" sequences instead of real
# newlines; the fakes reproduce that artifact.
CHANNELS_MARKDOWN = (
    "## My Channels (showing 2 of 2 total)\\n\\n"
    "### DM with Someone Else\\n"
    "- **ID:** D0OTHER\\n"
    "- **Type:** Direct Message\\n"
    "- **User ID:** UOTHER\\n"
    "- **Archived:** No\\n\\n"
    "### DM with Me\\n"
    "- **ID:** DSELF\\n"
    "- **Type:** Direct Message\\n"
    "- **User ID:** U0TEST\\n"
    "- **Archived:** No\\n"
)


@pytest.mark.asyncio
async def test_post_digest_to_slack_self_resolves_user_and_sends() -> None:
    client = FakeConnectorClient(
        {
            "slack_read_user_profile": "User ID: U0TEST\\nUsername: me",
            "slack_list_user_channels": CHANNELS_MARKDOWN,
            "slack_send_message": "sent",
        }
    )
    result = await gd._post_digest_to_slack_self("hello", client)
    assert result == "sent"
    send_tool, send_arguments = client.calls[2]
    assert send_tool == "slack_send_message"
    assert send_arguments == {"channel_id": "DSELF", "message": "hello"}


@pytest.mark.asyncio
async def test_post_digest_to_slack_self_fails_without_user_id() -> None:
    client = FakeConnectorClient({"slack_read_user_profile": "no id here"})
    with pytest.raises(RuntimeError, match="Slack user ID"):
        await gd._post_digest_to_slack_self("hello", client)


@pytest.mark.asyncio
async def test_post_digest_to_slack_self_fails_without_self_dm() -> None:
    client = FakeConnectorClient(
        {
            "slack_read_user_profile": "User ID: U0TEST",
            "slack_list_user_channels": CHANNELS_MARKDOWN.replace("U0TEST", "UOTHER"),
        }
    )
    with pytest.raises(RuntimeError, match="self-DM"):
        await gd._post_digest_to_slack_self("hello", client)
