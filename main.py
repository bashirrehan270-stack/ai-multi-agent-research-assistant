import os
from dotenv import load_dotenv
from ddgs import DDGS

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


load_dotenv()


def web_search(query: str, max_results: int = 3) -> str:
    """
    Searches the web using DuckDuckGo through the DDGS package.
    This is used by the Researcher Agent to gather external information.
    """
    try:
        results = DDGS().text(query, max_results=max_results)

        if not results:
            return "No search results found."

        formatted_results = []

        for index, result in enumerate(results, start=1):
            title = result.get("title", "No title")
            body = result.get("body", "No summary available")
            href = result.get("href", "No link available")

            formatted_results.append(
                f"{index}. {title}\nSummary: {body}\nSource: {href}"
            )

        return "\n\n".join(formatted_results)

    except Exception as error:
        return f"Search error: {str(error)}"


llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3
)


research_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a Researcher Agent.

Your job is to gather useful research notes for the given topic.
Use the provided web search results as supporting context.
Do not write the final article.
Do not add unsupported claims.
Organize your answer as structured research notes.

Your output should include:
- Background
- Key points
- Benefits
- Practical examples
- Suggested article sections
"""
        ),
        (
            "human",
            """
User topic:
{topic}

Web search results:
{search_results}

Create structured research notes for the Writer Agent.
"""
        )
    ]
)


writer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a Writer Agent.

Your job is to convert research notes into a clear beginner-friendly article.
Use only the research notes provided.
Do not mention that you are an AI agent.
Write in a professional but simple tone.

Your output should include:
- Title
- Introduction
- Main explanation
- Practical example
- Conclusion
"""
        ),
        (
            "human",
            """
Research notes:
{research_notes}

Write a short article based on these notes.
"""
        )
    ]
)


reviewer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
You are a Reviewer Agent.

Your job is to improve the article for clarity, structure, tone, and usefulness.
Keep the article beginner-friendly.
Remove repetition.
Make the final answer polished and ready to present.
Do not add new facts that are not already present in the draft.
"""
        ),
        (
            "human",
            """
Article draft:
{article_draft}

Review and improve this article.
"""
        )
    ]
)


output_parser = StrOutputParser()

research_chain = research_prompt | llm | output_parser
writer_chain = writer_prompt | llm | output_parser
reviewer_chain = reviewer_prompt | llm | output_parser


def run_multi_agent_workflow(topic: str) -> str:
    """
    Runs a sequential multi-agent workflow:
    Researcher Agent -> Writer Agent -> Reviewer Agent
    """

    print("\n--- Step 1: Researcher Agent ---")

    search_query = f"{topic} beginner explanation practical examples"
    search_results = web_search(search_query)

    research_notes = research_chain.invoke(
        {
            "topic": topic,
            "search_results": search_results
        }
    )

    print(research_notes)

    print("\n--- Step 2: Writer Agent ---")

    article_draft = writer_chain.invoke(
        {
            "research_notes": research_notes
        }
    )

    print(article_draft)

    print("\n--- Step 3: Reviewer Agent ---")

    final_article = reviewer_chain.invoke(
        {
            "article_draft": article_draft
        }
    )

    print(final_article)

    return final_article


if __name__ == "__main__":
    user_topic = input("Enter a topic for the multi-agent workflow: ")

    final_response = run_multi_agent_workflow(user_topic)

    print("\nFinal Reviewed Response:")
    print(final_response)