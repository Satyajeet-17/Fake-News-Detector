import os
import json
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_tavily import TavilySearch

load_dotenv()


class SourceAnalysis(BaseModel):

    website_name: str

    article_title: str

    article_url: str

    source_category: Literal[
        "GOVERNMENT",
        "ESTABLISHED_NEWS",
        "FACT_CHECKER",
        "UNKNOWN"
    ]

    evidence_type: Literal[
        "SUPPORTS",
        "CONTRADICTS",
        "MENTIONS_ONLY",
        "IRRELEVANT"
    ]

    evidence: str = Field(
        description="Specific evidence from the article"
    )


class NewsVerification(BaseModel):

    verdict: Literal[
        "SOURCE_FOUND",
        "NO_SOURCE_FOUND",
        "LIKELY_FAKE"
    ]

    explanation: str

    sources: list[SourceAnalysis]

    confidence: Literal[
        "LOW",
        "MEDIUM",
        "HIGH"
    ]


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0,
    timeout=30,
    max_retries=0
)

structured_llm = llm.with_structured_output(
    NewsVerification,
    method="json_schema"
)

tavily = TavilySearch(
    max_results=3,
    topic="news",
    search_depth="basic",
    include_answer=False,
    include_raw_content=False
)


def verify_news(title, body):

    print("\nSearching the internet...")

    # Generate multiple search queries
    queries = generate_search_queries(title, body)

    # Execute all searches in parallel
    results = search_multiple_queries(queries)

    # Remove duplicate articles
    results = remove_duplicate_results(results)

    print(f"\nTotal unique results: {len(results)}")

    # If no results are found, return schema-aligned fallback for React frontend
    if not results:
        return {
            "verdict": "NO_SOURCE_FOUND",
            "explanation": (
                "No relevant sources were found "
                "during the internet search."
            ),
            "sources": [],
            "confidence": "LOW"
        }

    # Prepare top 5 concise search results for fast Gemini synthesis
    formatted_results = []
    selected_results = results[:5]

    for result in selected_results:
        formatted_results.append({
            "title": result.get("title"),
            "url": result.get("url"),
            "content": (result.get("content") or "")[:800],
        })

    search_context = json.dumps(
        formatted_results,
        indent=2,
        ensure_ascii=False
    )

    prompt = f"""
      You are an expert news verification assistant.

      Your task is to investigate the submitted news
      using the provided internet search results.

      NEWS TITLE:
      {title}

      NEWS BODY:
      {body[:1200]}

      INTERNET SEARCH RESULTS:
      {search_context}

      INSTRUCTIONS:

      For EVERY relevant search result:
      1. Identify the website name.
      2. Extract the article title.
      3. Extract its URL.
      4. Classify the website.
      5. Determine whether the article supports,
         contradicts, or merely mentions the claim.
      6. Extract the relevant evidence.

      SOURCE CATEGORIES:
      GOVERNMENT: Official government websites and government agencies.
      ESTABLISHED_NEWS: Recognized news organizations such as Reuters, BBC, AP, CNN and similar publishers.
      FACT_CHECKER: Organizations specializing in fact-checking.
      UNKNOWN: Websites whose credibility cannot be established from the available information.

      EVIDENCE TYPES:
      SUPPORTS: Provides evidence supporting the news.
      CONTRADICTS: Provides evidence against the news.
      MENTIONS_ONLY: Mentions the topic without establishing whether the claim is true or false.
      IRRELEVANT: Does not provide useful evidence.

      IMPORTANT RULES:
      - Never invent websites or URLs.
      - Use only URLs from the search results.
      - Do not assume a source is credible simply because it appears in search results.
      - Do not classify a source based only on its domain if the publisher cannot be identified.
      - Do not confuse mentioning a claim with confirming it.
      - Do not assume that absence of evidence means fake news.
      - Consider publication dates.
      - Distinguish between partial and complete confirmation.

      VERDICT:
      SOURCE_FOUND: At least one source provides meaningful supporting evidence.
      NO_SOURCE_FOUND: No meaningful supporting evidence was identified.
      LIKELY_FAKE: Reliable evidence directly contradicts important claims.

      Return structured output.
      """

    print("\n========== SEARCH STATISTICS ==========")
    print("Total Tavily results:", len(results))
    print("Results sent to Gemini:", len(formatted_results))
    print("Approximate input characters:", len(prompt))
    print("Search context characters:", len(search_context))
    print("=======================================")

    response = structured_llm.invoke(prompt)

    return response


def generate_search_queries(title, body):
    clean_title = (title or "").strip()
    snippet = (body or "").strip()[:120]
    base_query = clean_title if clean_title else snippet

    return [
        f'"{base_query}"',
        f'{base_query} news reports latest developments',
        f'{base_query} official government announcement legislation',
        f'{base_query} fact check fake or misleading'
    ]


def search_multiple_queries(queries):
    def run_single(query):
        print("Querying Tavily:", query)
        results = tavily.invoke({"query": query})
        return results.get("results", [])

    all_results = []
    with ThreadPoolExecutor(max_workers=4) as executor:
        for batch in executor.map(run_single, queries):
            all_results.extend(batch)

    return all_results


def remove_duplicate_results(results):
    unique_results = {}

    for result in results:
        url = result.get("url")
        if url and url not in unique_results:
            unique_results[url] = result

    return list(unique_results.values())


if __name__ == "__main__":

    title = input("\nEnter news title: ")

    print("\nEnter news body:")

    body = input()

    result = verify_news(title, body)

    data = result.model_dump() if hasattr(result, "model_dump") else result

    print("\n========== NEWS VERIFICATION ==========")
    print("\nVerdict:", data["verdict"])
    print("\nExplanation:")
    print(data["explanation"])
    print("\nSOURCE ANALYSIS")

    for source in data.get("sources", []):
        print("\n------------------------------")
        print("Website:", source["website_name"])
        print("Article:", source["article_title"])
        print("URL:", source["article_url"])
        print("Category:", source["source_category"])
        print("Evidence Type:", source["evidence_type"])
        print("Evidence:", source["evidence"])
        print("------------------------------")

    print("\nConfidence:", data["confidence"])
    print("\n=======================================")