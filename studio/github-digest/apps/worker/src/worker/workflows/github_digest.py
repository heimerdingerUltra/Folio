"""GitHub catch-up digest: merged PRs since a date and PRs awaiting review, posted to Slack self-DM.

Runs on behalf of the user who starts it: GitHub and Slack calls resolve that user's
connector credentials, and the model call uses their identity too.
"""

import json
import re
from datetime import date, timedelta

import pydantic
import mistralai.workflows as workflows
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    chat_parse_to_model,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ConnectorClient,
    connector,
    uses_connectors,
)

github = connector("github_app")
slack = connector("slack")

MAX_OPEN_PRS = 50
MAX_MERGED_PRS = 100
MAX_MESSAGE_ITEMS = 20
BODY_CHARS = 800
SUMMARY_MODEL = "mistral-medium-latest"


class DigestInput(pydantic.BaseModel):
    repo: str
    since: date


class PrData(pydantic.BaseModel):
    number: int
    title: str
    url: str
    author: str
    body: str = ""
    summary: str = ""


class DigestOutput(pydantic.BaseModel):
    repo: str
    since: date
    merged: list[PrData]
    awaiting_review: list[PrData]


class SummaryItem(pydantic.BaseModel):
    number: int
    summary: str


class SummaryList(pydantic.BaseModel):
    items: list[SummaryItem]


def _tool_items(result: dict) -> list:
    data = json.loads(result["content"][0]["text"])
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("items", "result"):
            if isinstance(data.get(key), list):
                return data[key]
    return []


def _to_pr(item: dict) -> PrData:
    return PrData(
        number=item["number"],
        title=item.get("title") or "",
        url=item.get("html_url") or "",
        author=(item.get("user") or {}).get("login") or "",
        body=item.get("body") or "",
    )


def _build_message(repo: str, since: str, merged: list[PrData], awaiting: list[PrData]) -> str:
    def section(title: str, prs: list[PrData], empty: str) -> str:
        lines = [f"*{title} ({len(prs)})*"]
        if not prs:
            lines.append(f"_{empty}_")
        shown = prs[:MAX_MESSAGE_ITEMS]
        for pr in shown:
            lines.append(f"• <{pr.url}|#{pr.number} {pr.title}> — {pr.summary}")
        if len(prs) > len(shown):
            lines.append(f"_… and {len(prs) - len(shown)} more in the workflow result_")
        return "\n".join(lines)

    return "\n".join(
        [
            f"*GitHub digest: {repo}*",
            f"_Merged since {since}_",
            "",
            section("Merged", merged, "No PRs merged since this date."),
            "",
            section("Awaiting review", awaiting, "No PRs waiting on review."),
        ]
    )


async def _fetch_merged_prs(
    owner: str,
    repo: str,
    since: str,
    client: ConnectorClient,
) -> list[PrData]:
    result = await client.call_tool(
        tool_name="search_pull_requests",
        arguments={
            "owner": owner,
            "repo": repo,
            "query": f"is:merged merged:>={since}",
            "fields": ["number", "title", "html_url", "user", "body", "closed_at"],
            "perPage": MAX_MERGED_PRS,
        },
    )
    return [_to_pr(item) for item in _tool_items(result)]


@workflows.activity()
async def fetch_merged_prs(
    owner: str,
    repo: str,
    since: str,
    client: ConnectorClient = Depends(github),
) -> list[PrData]:
    return await _fetch_merged_prs(owner, repo, since, client)


async def _fetch_prs_awaiting_review(
    owner: str,
    repo: str,
    client: ConnectorClient,
) -> list[PrData]:
    result = await client.call_tool(
        tool_name="list_pull_requests",
        arguments={
            "owner": owner,
            "repo": repo,
            "state": "open",
            "sort": "updated",
            "direction": "desc",
            "fields": ["number", "title", "html_url", "user", "body", "requested_reviewers"],
            "perPage": MAX_OPEN_PRS,
        },
    )
    awaiting = []
    for item in _tool_items(result):
        pr = _to_pr(item)
        reviewers = item.get("requested_reviewers") or []
        reviews_result = await client.call_tool(
            tool_name="pull_request_read",
            arguments={
                "method": "get_reviews",
                "owner": owner,
                "repo": repo,
                "pullNumber": pr.number,
                "perPage": 1,
            },
        )
        if reviewers or not _tool_items(reviews_result):
            awaiting.append(pr)
    return awaiting


@workflows.activity(start_to_close_timeout=timedelta(minutes=5))
async def fetch_prs_awaiting_review(
    owner: str,
    repo: str,
    client: ConnectorClient = Depends(github),
) -> list[PrData]:
    return await _fetch_prs_awaiting_review(owner, repo, client)


@workflows.activity()
async def summarize_prs(section: str, prs: list[PrData]) -> list[PrData]:
    if not prs:
        return []
    lines = [
        f"PR #{pr.number} by {pr.author}: {pr.title}\nBody: {pr.body[:BODY_CHARS]}"
        for pr in prs
    ]
    request = ChatCompletionRequest(
        model=SUMMARY_MODEL,
        messages=[
            UserMessage(
                content=(
                    "You write one-line summaries of GitHub pull requests for a personal digest. "
                    f"For each pull request in the '{section}' section below, write one concise line "
                    "(maximum 20 words) describing what the pull request changes. Base the summary "
                    "only on the title and body provided. Return a JSON object with an items array; "
                    "each entry has number (the PR number) and summary (the one-line summary).\n\n"
                    + "\n\n".join(lines)
                )
            )
        ],
    )
    parsed = await chat_parse_to_model(SummaryList, request)
    summaries = {item.number: item.summary for item in parsed.items}
    return [
        pr.model_copy(update={"summary": summaries.get(pr.number) or pr.title}) for pr in prs
    ]


async def _post_digest_to_slack_self(message: str, client: ConnectorClient) -> str:
    # The Slack connector returns markdown with literal "\\n" sequences, not real newlines.
    profile = await client.call_tool(
        tool_name="slack_read_user_profile",
        arguments={"response_format": "detailed"},
    )
    profile_text = profile["content"][0]["text"].replace("\\n", "\n")
    user_match = re.search(r"User ID:\s*(\S+)", profile_text)
    if not user_match:
        raise RuntimeError("Could not resolve the current Slack user ID")
    user_id = user_match.group(1)
    channels = await client.call_tool(
        tool_name="slack_list_user_channels",
        arguments={"types": "im", "limit": 200},
    )
    channels_text = channels["content"][0]["text"].replace("\\n", "\n")
    channel_id = None
    for block in channels_text.split("### "):
        id_match = re.search(r"\*\*ID:\*\*\s*(\S+)", block)
        entry_user_match = re.search(r"\*\*User ID:\*\*\s*(\S+)", block)
        if id_match and entry_user_match and entry_user_match.group(1) == user_id:
            channel_id = id_match.group(1)
            break
    if not channel_id:
        raise RuntimeError(f"No self-DM channel found for Slack user {user_id}")
    result = await client.call_tool(
        tool_name="slack_send_message",
        arguments={"channel_id": channel_id, "message": message},
    )
    return result["content"][0]["text"]


@workflows.activity(retry_policy_max_attempts=1)
async def post_digest_to_slack_self(
    message: str,
    client: ConnectorClient = Depends(slack),
) -> str:
    return await _post_digest_to_slack_self(message, client)


@workflows.workflow.define(name="github-digest", on_behalf_of=True)
@uses_connectors(github, slack)
class GithubDigestWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: DigestInput) -> DigestOutput:
        owner, repo = input.repo.split("/", 1)
        since = input.since.isoformat()
        merged = await fetch_merged_prs(owner, repo, since)
        awaiting = await fetch_prs_awaiting_review(owner, repo)
        merged = await summarize_prs(f"merged since {since}", merged)
        awaiting = await summarize_prs("waiting on review", awaiting)
        await post_digest_to_slack_self(_build_message(input.repo, since, merged, awaiting))
        return DigestOutput(
            repo=input.repo,
            since=input.since,
            merged=merged,
            awaiting_review=awaiting,
        )
