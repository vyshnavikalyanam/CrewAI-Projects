
import os
import json
import tempfile
import asyncio
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Load API keys from the .env file
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GEMINI_API_KEY or not GOOGLE_API_KEY:
    raise RuntimeError(
        "Gemini API keys not found. Check your .env file."
    )

# Make keys available to CrewAI and Google GenAI
os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY
os.environ["GOOGLE_API_KEY"] = GOOGLE_API_KEY

app = FastAPI(
    title="CrewAI - 10 AI Projects",
    description="FastAPI backend for ten CrewAI projects",
    version="1.0.0"
)


# Common request format required by the mentor
class AgentRequest(BaseModel):
    input: str


# Common response format required by the mentor
class AgentResponse(BaseModel):
    output: str


@app.get("/")
def home():
    return {
        "message": "CrewAI Backend is running!",
        "projects": 10
    }


# We will add the ten POST endpoints below.

# ==========================================
# PROJECT 1: GENERAL BLOG POST GENERATION
# ==========================================

from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import tool
from ddgs import DDGS


@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Search the internet and return relevant sources."""

    try:
        results = DDGS().text(query, max_results=6)

        if not results:
            return "No search results found."

        output = []

        for i, item in enumerate(results, start=1):
            output.append(
                f"Source {i}\n"
                f"Title: {item.get('title', '')}\n"
                f"URL: {item.get('href', '')}\n"
                f"Summary: {item.get('body', '')}"
            )

        return "\n\n".join(output)

    except Exception as e:
        return f"Search error: {str(e)}"


@app.post("/agent1", response_model=AgentResponse)
async def agent1_blog(request: AgentRequest):

    topic = request.input.strip()

    if not topic:
        raise HTTPException(
            status_code=400,
            detail="Please provide a valid blog topic."
        )

    try:
        llm = LLM(
            model="gemini/gemini-3.1-flash-lite-preview",
            api_key=GEMINI_API_KEY,
            temperature=0.3
        )

        researcher = Agent(
            role="Expert Researcher",
            goal="Research any given topic thoroughly and collect accurate information.",
            backstory="You are an experienced research analyst capable of researching technology, science, business, education, history and other domains.",
            tools=[duckduckgo_search],
            llm=llm,
            verbose=True
        )

        writer = Agent(
            role="Professional Blog Writer",
            goal="Create an engaging and informative approximately 600-word blog post.",
            backstory="You transform research into clear, interesting and easy-to-understand articles.",
            llm=llm,
            verbose=True
        )

        editor = Agent(
            role="Professional Blog Editor",
            goal="Improve grammar, clarity, tone and factual accuracy.",
            backstory="You ensure every blog post is accurate, professional and well structured.",
            llm=llm,
            verbose=True
        )

        research_task = Task(
            description="""
            Research the following topic: {topic}

            Cover its background, important concepts, applications,
            benefits, challenges, examples and future possibilities
            wherever relevant.

            Use DuckDuckGo search. Include source titles, URLs
            and summaries. Do not invent facts or sources.
            Do not assume the topic is related to agriculture.
            """,
            expected_output="Comprehensive research notes with facts, examples and source URLs.",
            agent=researcher
        )

        writing_task = Task(
            description="""
            Write an approximately 600-word blog post about {topic}.

            Use the research provided.

            Include an engaging title, introduction, Markdown headings,
            simple explanations, practical examples, benefits,
            challenges, conclusion and references with source URLs.

            Do not invent statistics or unsupported claims.
            Return the blog post in Markdown.
            """,
            expected_output="An approximately 600-word Markdown blog post.",
            agent=writer,
            context=[research_task]
        )

        editing_task = Task(
            description="""
            Review and improve the blog post about {topic}.

            Correct grammar and spelling, improve readability,
            remove repetition, preserve the original meaning,
            keep the article close to 600 words and retain references.

            Do not introduce unsupported facts.
            Return only the final edited blog in Markdown.
            """,
            expected_output="A polished and accurate Markdown blog post.",
            agent=editor,
            context=[research_task, writing_task]
        )

        blog_crew = Crew(
            agents=[researcher, writer, editor],
            tasks=[research_task, writing_task, editing_task],
            process=Process.sequential,
            verbose=True
        )

        result = await blog_crew.kickoff_async(
            inputs={"topic": topic}
        )

        final_blog = result.raw

        if not final_blog or not final_blog.strip():
            raise RuntimeError("The blog generation returned empty output.")

        return {"output": final_blog}

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 1 failed: {str(e)}"
        )


# ==========================================
# PROJECT 2: WEBSITE AND COMPETITOR ANALYSIS
# ==========================================

from typing import Type
from pydantic import Field
from crewai.tools import BaseTool
from crewai_tools import ScrapeWebsiteTool
from ddgs import DDGS


class SearchInput(BaseModel):
    query: str = Field(
        ...,
        description="Search for competitor news and announcements."
    )


class DuckDuckGoSearchTool(BaseTool):
    name: str = "DuckDuckGo search"
    description: str = (
        "Search the web for competitor news, announcements "
        "and product updates."
    )
    args_schema: Type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:
        try:
            with DDGS() as search_client:
                results = list(
                    search_client.text(query, max_results=5)
                )

            if not results:
                return f"No results found for: {query}"

            return "\n\n".join(
                f"Title: {r.get('title', 'N/A')}\n"
                f"URL: {r.get('href', 'N/A')}\n"
                f"Snippet: {r.get('body', 'N/A')}"
                for r in results
            )

        except Exception as exc:
            return f"Search failed: {str(exc)}"


class FileWriterInput(BaseModel):
    filename: str = Field(..., description="Output filename: report.md")
    content: str = Field(..., description="Complete Markdown report.")


class CompetitorFileWriter(BaseTool):
    name: str = "FileWriter"
    description: str = (
        "Save the complete competitor analysis Markdown report."
    )
    args_schema: Type[BaseModel] = FileWriterInput
    output_path: str

    def _run(self, filename: str, content: str) -> str:
        if filename != "report.md":
            return "Error: Only report.md is permitted."

        if not content.strip():
            return "Error: Report content is empty."

        try:
            path = Path(self.output_path)
            path.write_text(content, encoding="utf-8")

            return (
                f"Saved report successfully: {path} "
                f"({path.stat().st_size} bytes)."
            )

        except OSError as exc:
            return f"File-writing error: {exc}"

@app.post("/agent2", response_model=AgentResponse)
async def agent2_competitor_analysis(request: AgentRequest):

    try:
        # ------------------------------------------
        # STAGE 1: ACCEPT JSON OR NORMAL TEXT INPUT
        # ------------------------------------------

        competitors = None

        try:
            data = json.loads(request.input)

            if isinstance(data, dict) and "competitors" in data:
                competitors = data["competitors"]

        except json.JSONDecodeError:
            pass

        # If structured competitor data was not supplied,
        # extract competitors from the normal-language request.
        if competitors is None:

            llm = LLM(
                model="gemini/gemini-3.1-flash-lite",
                api_key=GEMINI_API_KEY,
                temperature=0.2
            )

            parser_agent = Agent(
                role="Competitor Input Analyst",
                goal=(
                    "Identify exactly three competitors and their "
                    "official website URLs from a natural-language request."
                ),
                backstory=(
                    "You accurately identify competitor names and "
                    "official website URLs. Return only valid JSON."
                ),
                llm=llm,
                verbose=False,
                allow_delegation=False
            )

            parser_task = Task(
                description=f"""
                Read this user request:

                {request.input}

                Identify exactly three competitors requested by the user.

                Determine their official website URLs.

                Return ONLY valid JSON in this exact format:

                {{
                    "competitors": [
                        {{"name": "Name 1", "url": "https://example1.com"}},
                        {{"name": "Name 2", "url": "https://example2.com"}},
                        {{"name": "Name 3", "url": "https://example3.com"}}
                    ]
                }}

                Do not include Markdown code fences or explanations.
                Do not invent competitor names or website URLs.
                """,
                expected_output=(
                    "Valid JSON containing exactly three competitors "
                    "with their official website URLs."
                ),
                agent=parser_agent
            )

            parser_crew = Crew(
                agents=[parser_agent],
                tasks=[parser_task],
                verbose=False
            )

            parsed_result = await parser_crew.kickoff_async()
            parsed_text = str(parsed_result).strip()

            # Remove Markdown code fences if returned by the model.
            if parsed_text.startswith("```"):
                parsed_text = parsed_text.split("\n", 1)[-1]
                parsed_text = parsed_text.rsplit("```", 1)[0].strip()

            parsed_data = json.loads(parsed_text)

            if not isinstance(parsed_data, dict):
                raise ValueError(
                    "Unable to identify the competitors. "
                    "Please mention exactly three competitors."
                )

            competitors = parsed_data.get("competitors")

        # ------------------------------------------
        # STAGE 2: VALIDATE COMPETITOR INFORMATION
        # ------------------------------------------

        if not isinstance(competitors, list) or len(competitors) != 3:
            raise ValueError(
                "Please provide exactly three competitors."
            )

        for competitor in competitors:

            if not isinstance(competitor, dict):
                raise ValueError(
                    "Each competitor must be an object."
                )

            name = competitor.get("name", "")
            url = competitor.get("url", "")

            if not isinstance(name, str) or not isinstance(url, str):
                raise ValueError(
                    "Every competitor must have a valid name and URL."
                )

            name = name.strip()
            url = url.strip()

            if not name or not url.startswith(("https://", "http://")):
                raise ValueError(
                    "Every competitor must have a name and valid URL."
                )

            competitor["name"] = name
            competitor["url"] = url

        competitors_text = "\n".join(
            f"- {c['name']}: {c['url']}"
            for c in competitors
        )

        # ------------------------------------------
        # STAGE 3: CONFIGURE MODEL
        # ------------------------------------------

        llm = LLM(
            model="gemini/gemini-3.1-flash-lite",
            api_key=GEMINI_API_KEY,
            temperature=0.2
        )

        with tempfile.TemporaryDirectory() as temp_dir:

            report_path = str(Path(temp_dir) / "report.md")

            site_scraper = ScrapeWebsiteTool()
            news_search_tool = DuckDuckGoSearchTool()

            file_writer = CompetitorFileWriter(
                output_path=report_path
            )

            # ------------------------------------------
            # STAGE 4: CREATE FOUR AGENTS
            # ------------------------------------------

            site_scraper_agent = Agent(
                role="Site Scraper",
                goal=(
                    "Inspect competitor websites and extract products, "
                    "features, target audiences and positioning."
                ),
                backstory=(
                    "You are a careful website research specialist. "
                    "Preserve source URLs and never invent information."
                ),
                tools=[site_scraper],
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=5
            )

            pricing_analyst_agent = Agent(
                role="Pricing Analyst",
                goal=(
                    "Compare public pricing plans, currencies, billing "
                    "periods, free tiers and restrictions."
                ),
                backstory=(
                    "You research competitor pricing and clearly mark "
                    "unverified information instead of guessing."
                ),
                tools=[site_scraper],
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=5
            )

            news_analyst_agent = Agent(
                role="News Analyst",
                goal=(
                    "Find relevant public news, product releases, "
                    "partnerships and announcements."
                ),
                backstory=(
                    "You are a business news researcher. Preserve "
                    "source titles, URLs and available dates."
                ),
                tools=[news_search_tool],
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=5
            )

            strategist_agent = Agent(
                role="Strategist",
                goal=(
                    "Prepare a competitor comparison, separate SWOT "
                    "analyses and evidence-based recommendations."
                ),
                backstory=(
                    "You are a competitive strategy analyst. "
                    "Distinguish facts from analysis and disclose uncertainty."
                ),
                tools=[file_writer],
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=5
            )

            # ------------------------------------------
            # STAGE 5: DEFINE FOUR TASKS
            # ------------------------------------------

            scraping_task = Task(
                description=f"""
                Research these three competitors:
                {competitors_text}

                Scrape each supplied website. Extract product names,
                features, target audiences, positioning and announcements.
                Preserve source URLs. Separate facts from inferences.
                Identify inaccessible websites and never invent information.
                """,
                expected_output=(
                    "Markdown research covering all three competitors "
                    "with source URLs and research limitations."
                ),
                agent=site_scraper_agent
            )

            pricing_task = Task(
                description=f"""
                Research public pricing for:
                {competitors_text}

                Inspect the websites and publicly linked pricing pages.
                Record plan names, prices, currencies, billing frequency,
                free tiers and restrictions. Include source URLs.
                Mark missing or unverified prices as Not verified.
                Present a Markdown comparison table.
                """,
                expected_output=(
                    "Markdown pricing comparison table with source URLs "
                    "and missing-data notes."
                ),
                agent=pricing_analyst_agent
            )

            news_task = Task(
                description=f"""
                Research recent news concerning:
                {competitors_text}

                Search separately for each competitor. Find product
                launches, feature releases, partnerships and announcements.
                Include source titles, URLs, available publication dates
                and summaries. Do not invent events or dates.
                """,
                expected_output=(
                    "Markdown news briefing grouped by competitor "
                    "with sources and research limitations."
                ),
                agent=news_analyst_agent
            )

            strategy_task = Task(
                description=f"""
                Create the final competitor analysis for:
                {competitors_text}

                Use the findings from the three preceding tasks.

                Include:
                1. Executive Summary
                2. Competitor Overview
                3. Product and Feature Comparison
                4. Pricing Comparison
                5. Recent News and Developments
                6. Separate SWOT Analysis for EACH competitor
                7. Comparative Insights and Recommendations
                8. Sources and Research Limitations

                Use Markdown headings and tables. Include source URLs.
                Do not fabricate missing information.

                Save the COMPLETE report using FileWriter with
                filename='report.md' and the full report content.
                """,
                expected_output=(
                    "Complete Markdown competitor analysis with all "
                    "eight sections, separate SWOT analyses and sources. "
                    "The report must be saved using FileWriter."
                ),
                agent=strategist_agent,
                context=[
                    scraping_task,
                    pricing_task,
                    news_task
                ]
            )

            # ------------------------------------------
            # STAGE 6: CREATE AND EXECUTE CREW
            # ------------------------------------------

            crew = Crew(
                agents=[
                    site_scraper_agent,
                    pricing_analyst_agent,
                    news_analyst_agent,
                    strategist_agent
                ],
                tasks=[
                    scraping_task,
                    pricing_task,
                    news_task,
                    strategy_task
                ],
                process=Process.sequential,
                verbose=True
            )

            await crew.kickoff_async()

            report_file = Path(report_path)

            if not report_file.exists() or not report_file.stat().st_size:
                raise RuntimeError(
                    "The Strategist did not successfully save report.md."
                )

            report_content = report_file.read_text(
                encoding="utf-8"
            )

            return {"output": report_content}

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail=(
                "Unable to identify exactly three competitors "
                "with valid website URLs. Please provide clearer input."
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 2 failed: {str(exc)}"
        )


# ==========================================
# PROJECT 3: MEETING NOTES GENERATION
# ==========================================

from crewai_tools import FileReadTool, FileWriterTool


@app.post("/agent3", response_model=AgentResponse)
async def agent3_meeting_notes(request: AgentRequest):

    transcript = request.input.strip()

    if not transcript:
        raise HTTPException(
            status_code=400,
            detail="Please provide a meeting transcript."
        )

    try:
        llm = LLM(
            model="gemini/gemini-3.1-flash-lite",
            api_key=GEMINI_API_KEY,
            temperature=0.1
        )

        with tempfile.TemporaryDirectory() as temp_dir:

            transcript_path = Path(temp_dir) / "transcript.txt"
            output_path = Path(temp_dir) / "notes.md"

            transcript_path.write_text(
                transcript,
                encoding="utf-8"
            )

            read_transcript_tool = FileReadTool(
                file_path=str(transcript_path)
            )

            write_notes_tool = FileWriterTool()

            summarizer = Agent(
                role="Meeting Summarizer",
                goal=(
                    "Produce an accurate meeting summary "
                    "in exactly five concise lines."
                ),
                backstory=(
                    "You are a meticulous meeting analyst. "
                    "You identify main topics, progress, important "
                    "dates and outcomes without inventing information."
                ),
                tools=[read_transcript_tool],
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=3
            )

            action_finder = Agent(
                role="Action Item Finder",
                goal=(
                    "Extract every actionable commitment, identifying "
                    "the owner and due date when explicitly available."
                ),
                backstory=(
                    "You specialize in meeting accountability. "
                    "You distinguish assigned actions from general "
                    "discussion and never invent missing details."
                ),
                tools=[read_transcript_tool],
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=3
            )

            decision_logger = Agent(
                role="Meeting Decision Logger",
                goal=(
                    "Record only decisions explicitly made "
                    "during the meeting."
                ),
                backstory=(
                    "You are a careful decision recorder. "
                    "You distinguish confirmed decisions from "
                    "proposals, questions and future plans."
                ),
                tools=[read_transcript_tool],
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=3
            )

            formatter = Agent(
                role="Meeting Notes Formatter",
                goal=(
                    "Combine the summary, action items and decisions "
                    "into one clean Markdown document."
                ),
                backstory=(
                    "You are an experienced meeting secretary. "
                    "You create accurate and readable meeting notes."
                ),
                tools=[write_notes_tool],
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=3
            )

            summary_task = Task(
                description="""
                Read the meeting transcript at {transcript_path}
                using the available file-reading tool.

                Produce exactly FIVE numbered lines summarizing
                the important topics, commitments, dates and outcomes.

                Use only information supported by the transcript.
                Do not invent missing details.
                """,
                expected_output=(
                    "Exactly five numbered lines containing "
                    "a factual meeting summary."
                ),
                agent=summarizer,
                async_execution=True
            )

            action_task = Task(
                description="""
                Read the meeting transcript at {transcript_path}.

                Extract every distinct action item.

                For each action, identify:
                - Action description
                - Owner
                - Due date

                Present the results in a Markdown table.
                If an owner or due date is missing, write
                'Not specified'.

                Do not mistake suggestions for assigned commitments.
                """,
                expected_output=(
                    "Markdown table with Action Item, Owner "
                    "and Due Date columns."
                ),
                agent=action_finder,
                async_execution=True
            )

            decision_task = Task(
                description="""
                Read the meeting transcript at {transcript_path}.

                Record only decisions explicitly agreed upon
                or confirmed.

                Present the results as a numbered list.
                If no confirmed decisions exist, state that clearly.

                Do not invent decisions.
                """,
                expected_output=(
                    "Numbered list of confirmed meeting decisions "
                    "or a statement that none were found."
                ),
                agent=decision_logger,
                async_execution=True
            )

            formatting_task = Task(
                description="""
                Create the final meeting notes using all three
                preceding task outputs.

                Use these exact Markdown sections:

                # Meeting Notes
                ## Summary
                ## Action Items
                ## Decisions

                Requirements:
                1. Preserve exactly five numbered summary lines.
                2. Include all action items, owners and due dates.
                3. Include confirmed decisions.
                4. Use 'Not specified' for missing owners or dates.
                5. Do not invent information.
                6. Avoid duplicate action items.
                7. Save the document using FileWriterTool.
                8. Use this absolute output path: {output_path}.
                9. Return the complete Markdown document.
                """,
                expected_output=(
                    "Complete Markdown meeting notes saved to notes.md."
                ),
                agent=formatter,
                context=[
                    summary_task,
                    action_task,
                    decision_task
                ]
            )

            meeting_notes_crew = Crew(
                agents=[
                    summarizer,
                    action_finder,
                    decision_logger,
                    formatter
                ],
                tasks=[
                    summary_task,
                    action_task,
                    decision_task,
                    formatting_task
                ],
                process=Process.sequential,
                verbose=True
            )

            result = await meeting_notes_crew.kickoff_async(
                inputs={
                    "transcript_path": str(transcript_path),
                    "output_path": str(output_path)
                }
            )

            final_markdown = (
                getattr(result, "raw", None) or str(result)
            ).strip()

            # Remove optional Markdown code fences
            if final_markdown.startswith("```markdown"):
                final_markdown = final_markdown[
                    len("```markdown"):
                ].strip()
            elif final_markdown.startswith("```md"):
                final_markdown = final_markdown[
                    len("```md"):
                ].strip()

            if final_markdown.endswith("```"):
                final_markdown = final_markdown[:-3].strip()

            if not output_path.exists() or not output_path.stat().st_size:
                output_path.write_text(
                    final_markdown,
                    encoding="utf-8"
                )

            saved_notes = output_path.read_text(
                encoding="utf-8"
            ).strip()

            if not saved_notes:
                raise RuntimeError(
                    "Meeting notes generation returned empty output."
                )

            required_sections = [
                "## Summary",
                "## Action Items",
                "## Decisions"
            ]

            missing = [
                section for section in required_sections
                if section.lower() not in saved_notes.lower()
            ]

            if missing:
                raise RuntimeError(
                    f"Generated notes are missing sections: {missing}"
                )

            return {"output": saved_notes}

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 3 failed: {str(exc)}"
        )

# ==========================================
# PROJECT 4: SALES DATA ANALYSIS
# ==========================================

import re
import pandas as pd

from crewai.tools import BaseTool
from pydantic import Field
from typing import Type


class SalesFileInput(BaseModel):
    file_path: str = Field(
        description="Path to the sales CSV file."
    )


class SalesReportWriteInput(BaseModel):
    file_path: str = Field(
        description="Destination path for the Markdown report."
    )
    content: str = Field(
        description="Complete Markdown report content."
    )


class SalesFileReadTool(BaseTool):
    name: str = "FileReadTool"
    description: str = (
        "Read the sales CSV and return its column names, "
        "row count and a limited preview."
    )
    args_schema: Type[BaseModel] = SalesFileInput
    input_path: str

    def _run(self, file_path: str) -> str:
        if Path(file_path).resolve() != Path(self.input_path).resolve():
            return "ERROR: Only the configured sales CSV may be read."

        path = Path(self.input_path)

        if not path.is_file():
            return "ERROR: Sales CSV file not found."

        data = pd.read_csv(path)

        return json.dumps({
            "file": path.name,
            "rows": len(data),
            "columns": list(data.columns),
            "preview": data.head(5).fillna("").to_dict(
                orient="records"
            )
        }, default=str, ensure_ascii=False)


class PandasSalesAnalysisTool(BaseTool):
    name: str = "PandasSalesAnalysisTool"
    description: str = (
        "Calculate verified numerical statistics from the sales CSV, "
        "including numeric summaries, missing values, candidate sales "
        "columns and categorical summaries."
    )
    args_schema: Type[BaseModel] = SalesFileInput
    input_path: str

    def _run(self, file_path: str) -> str:
        if Path(file_path).resolve() != Path(self.input_path).resolve():
            return "ERROR: Only the configured sales CSV may be analyzed."

        path = Path(self.input_path)

        if not path.is_file():
            return "ERROR: Sales CSV file not found."

        data = pd.read_csv(path)

        numeric = data.select_dtypes(include="number")
        numeric_summary = {}

        for column in numeric.columns:
            series = numeric[column].dropna()

            numeric_summary[column] = {
                "count": int(series.count()),
                "sum": float(series.sum()) if len(series) else None,
                "mean": float(series.mean()) if len(series) else None,
                "min": float(series.min()) if len(series) else None,
                "max": float(series.max()) if len(series) else None
            }

        sales_candidates = [
            c for c in data.columns
            if re.search(
                r"(^|[^a-z])(revenue|sales|sales_amount|total_sales)([^a-z]|$)",
                str(c),
                flags=re.IGNORECASE
            )
        ]

        categorical_summaries = {}

        for column in data.select_dtypes(
            include=["object", "category", "bool"]
        ).columns:
            categorical_summaries[column] = {
                str(k): int(v)
                for k, v in data[column].value_counts(
                    dropna=False
                ).head(10).items()
            }

        output = {
            "file": path.name,
            "row_count": int(len(data)),
            "column_names": list(data.columns),
            "missing_values": {
                str(k): int(v)
                for k, v in data.isna().sum().items()
            },
            "numeric_summary": numeric_summary,
            "candidate_sales_columns": sales_candidates,
            "categorical_top_values": categorical_summaries,
            "date_like_columns": [
                str(c) for c in data.columns
                if re.search(r"date|time|week", str(c), re.I)
            ],
            "rules": [
                "Statistics are calculated using pandas.",
                "Do not describe quantity or price as revenue.",
                "Do not claim trends without valid date comparisons.",
                "Do not infer causation from descriptive statistics."
            ]
        }

        return json.dumps(output, indent=2, ensure_ascii=False)


class SalesFileWriter(BaseTool):
    name: str = "FileWriter"
    description: str = (
        "Save the complete approved Markdown sales report "
        "to the configured report path."
    )
    args_schema: Type[BaseModel] = SalesReportWriteInput
    output_path: str

    def _run(self, file_path: str, content: str) -> str:
        if Path(file_path).resolve() != Path(self.output_path).resolve():
            return "ERROR: Invalid report output path."

        if not content.strip():
            return "ERROR: Cannot save an empty report."

        path = Path(self.output_path)
        path.write_text(
            content.strip() + "\n",
            encoding="utf-8"
        )

        return (
            f"SUCCESS: Report saved to {path}; "
            f"{path.stat().st_size} bytes."
        )


@app.post("/agent4", response_model=AgentResponse)
async def agent4_sales_analysis(request: AgentRequest):

    try:
        # Accept either raw CSV text or JSON containing {"csv": "..."}
        try:
            parsed_input = json.loads(request.input)

            if isinstance(parsed_input, dict):
                csv_content = parsed_input.get("csv", "")
            else:
                csv_content = request.input

        except json.JSONDecodeError:
            csv_content = request.input

        if not isinstance(csv_content, str) or not csv_content.strip():
            raise ValueError("Please provide valid CSV content.")

        with tempfile.TemporaryDirectory() as temp_dir:

            input_csv = Path(temp_dir) / "sales.csv"
            output_md = Path(temp_dir) / "report.md"

            input_csv.write_text(
                csv_content,
                encoding="utf-8-sig"
            )

            # Validate the CSV before starting the Crew.
            try:
                df_preview = pd.read_csv(input_csv)
            except Exception as exc:
                raise ValueError(
                    f"Unable to read the CSV: {str(exc)}"
                )

            if df_preview.empty:
                raise ValueError("The CSV contains no data rows.")

            if len(df_preview.columns) == 0:
                raise ValueError("The CSV has no columns.")

            input_path = str(input_csv)
            output_path = str(output_md)

            llm = LLM(
                model="gemini/gemini-3.1-flash-lite",
                api_key=GEMINI_API_KEY,
                temperature=0.1
            )

            file_reader = SalesFileReadTool(
                input_path=input_path
            )

            pandas_tool = PandasSalesAnalysisTool(
                input_path=input_path
            )

            file_writer = SalesFileWriter(
                output_path=output_path
            )

            data_analyst = Agent(
                role="Data Analyst",
                goal=(
                    "Inspect the sales CSV and produce accurate, "
                    "evidence-based descriptive statistics."
                ),
                backstory=(
                    "You are a careful sales data analyst. You inspect "
                    "CSV structure and use pandas-generated statistics. "
                    "You distinguish revenue, quantity, prices and "
                    "other numerical measures. Never invent missing "
                    "fields or unsupported trends."
                ),
                llm=llm,
                tools=[file_reader, pandas_tool],
                verbose=True,
                allow_delegation=False,
                max_iter=5
            )

            insight_writer = Agent(
                role="Insight Writer",
                goal=(
                    "Turn verified sales statistics into exactly "
                    "three useful findings for a concise report."
                ),
                backstory=(
                    "You explain numerical results in clear language. "
                    "You prioritize important patterns, comparisons "
                    "and data-quality observations. Never invent "
                    "causes, targets, forecasts or missing context."
                ),
                llm=llm,
                verbose=True,
                allow_delegation=False,
                max_iter=4
            )

            reviewer = Agent(
                role="Reviewer",
                goal=(
                    "Check every numerical statement against the "
                    "analyst's statistics and approve a correct report."
                ),
                backstory=(
                    "You are a rigorous business-report reviewer. "
                    "Verify every reported value and its meaning. "
                    "Reject unsupported claims and arithmetic errors. "
                    "Preserve exactly three main findings and save "
                    "the final report using FileWriter."
                ),
                llm=llm,
                tools=[pandas_tool, file_writer],
                verbose=True,
                allow_delegation=False,
                max_iter=5
            )

            analysis_task = Task(
                description=f"""
                Analyze the weekly sales CSV at:
                {input_path}

                Follow these steps:

                1. Use FileReadTool to inspect the CSV structure.
                2. Use PandasSalesAnalysisTool to calculate statistics.
                3. Identify relevant sales columns from actual headers.
                4. Report row count, missing values, numeric summaries
                   and useful category summaries.
                5. Explain what each numerical field represents.
                6. Do not call quantity or unit price revenue.
                7. Do not claim weekly trends without valid date data.
                8. Identify limitations caused by missing columns.

                Return structured analyst findings with actual values.
                Do not write the final report at this stage.
                """,
                expected_output=(
                    "Structured analysis containing CSV metadata, "
                    "verified statistics, category summaries, "
                    "missing values and limitations."
                ),
                agent=data_analyst
            )

            insight_task = Task(
                description="""
                Write exactly THREE numbered key findings based on
                the Data Analyst's task output.

                Requirements:
                1. Use only the supplied analyst results.
                2. Include numerical evidence where relevant.
                3. Explain why each finding matters.
                4. Prefer observations about sales amounts, products,
                   categories and data quality when supported.
                5. Do not force findings for unavailable fields.
                6. Do not invent causes, targets or forecasts.
                7. Qualify comparisons when data is limited.

                Return only the three findings and supporting evidence.
                """,
                expected_output=(
                    "Exactly three evidence-based findings with "
                    "relevant numerical evidence."
                ),
                agent=insight_writer,
                context=[analysis_task]
            )

            review_task = Task(
                description=f"""
                Produce the final Markdown report.

                INPUT CSV:
                {input_path}

                Use the preceding Data Analyst and Insight Writer outputs.

                REQUIRED REPORT STRUCTURE:

                # Weekly Sales Report

                ## 1. Overview
                Describe the dataset, row count and available sales fields.

                ## 2. Key Findings
                Include exactly three numbered findings.

                ## 3. Data Quality and Limitations
                Describe missing values and limitations.

                ## 4. Conclusion
                Provide a short evidence-based summary.

                REVIEW PROCEDURE:

                1. Call PandasSalesAnalysisTool on the original CSV.
                2. Compare every numerical claim with fresh pandas results.
                3. Correct unsupported or incorrect claims.
                4. Do not invent statistics or causal explanations.
                5. Preserve exactly three main findings.
                6. Use readable Markdown and concise business language.
                7. Use FileWriter to save the complete report to:
                   {output_path}
                8. Confirm successful saving.

                Return the final report content and save confirmation.
                Do not claim the report was saved unless FileWriter confirms.
                """,
                expected_output=(
                    "Reviewed Markdown sales report with exactly "
                    "three findings and file-save confirmation."
                ),
                agent=reviewer,
                context=[analysis_task, insight_task]
            )

            crew = Crew(
                agents=[
                    data_analyst,
                    insight_writer,
                    reviewer
                ],
                tasks=[
                    analysis_task,
                    insight_task,
                    review_task
                ],
                process=Process.sequential,
                verbose=True
            )

            await crew.kickoff_async(
                inputs={"input_csv": input_path}
            )

            if not output_md.exists() or not output_md.stat().st_size:
                raise RuntimeError(
                    "The Reviewer did not successfully create report.md."
                )

            report_text = output_md.read_text(
                encoding="utf-8"
            )

            required_headings = [
                "# Weekly Sales Report",
                "## 1. Overview",
                "## 2. Key Findings",
                "## 3. Data Quality and Limitations",
                "## 4. Conclusion"
            ]

            missing_headings = [
                heading for heading in required_headings
                if heading not in report_text
            ]

            if missing_headings:
                raise RuntimeError(
                    "The generated report is missing required sections: "
                    + ", ".join(missing_headings)
                )

            findings_match = re.search(
                r"## 2\. Key Findings\s*(.*?)(?=\n## |\Z)",
                report_text,
                flags=re.DOTALL
            )

            if not findings_match:
                raise RuntimeError(
                    "The Key Findings section is missing."
                )

            findings = re.findall(
                r"(?m)^\s*\d+[.)]\s+",
                findings_match.group(1)
            )

            if len(findings) != 3:
                raise RuntimeError(
                    "The report must contain exactly three key findings."
                )

            return {"output": report_text}

    except (ValueError, pd.errors.ParserError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid sales CSV: {str(exc)}"
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 4 failed: {str(exc)}"
        )


# ==========================================
# PROJECT 5: CUSTOMER SUPPORT TICKET HANDLING
# ==========================================

from crewai.flow.flow import Flow, start, listen, router, or_


def run_customer_support(ticket_input):

    llm = LLM(
        model="gemini/gemini-3.1-flash-lite",
        api_key=GEMINI_API_KEY,
        temperature=0
    )

    def make_agent(role, goal, backstory):
        return Agent(
            role=role,
            goal=goal,
            backstory=backstory,
            llm=llm,
            allow_delegation=False,
            verbose=False,
            max_iter=3
        )

    categorizer = make_agent(
        role="Customer Support Ticket Categorizer",
        goal="Assign every ticket to exactly one supported category.",
        backstory=(
            "Classify support requests using the actual issue. "
            "Supported labels are billing, account_access, and other. "
            "Output only the label."
        )
    )

    billing_handler = make_agent(
        role="Billing Support Specialist",
        goal="Analyze billing complaints and propose a safe resolution.",
        backstory=(
            "Handle duplicate charges, invoices, subscriptions and "
            "payment disputes. Never claim a refund was processed "
            "without a real payment-system tool."
        )
    )

    access_handler = make_agent(
        role="Account Access Support Specialist",
        goal="Help customers with login and account-access problems.",
        backstory=(
            "Troubleshoot sign-in, password resets and account access. "
            "Never ask customers to share passwords or authentication codes."
        )
    )

    other_handler = make_agent(
        role="Technical and Feature Support Specialist",
        goal="Help with technical issues and feature requests.",
        backstory=(
            "Diagnose technical problems, suggest practical steps "
            "and identify issues requiring further investigation."
        )
    )

    resolver = make_agent(
        role="Customer Support Resolution Specialist",
        goal="Produce a clear final customer-facing response.",
        backstory=(
            "Create concise, polite responses using specialist findings. "
            "Preserve facts, next steps and limitations. Never claim "
            "external actions have occurred unless verified."
        )
    )

    def run_agent_task(agent, description, expected_output):
        task = Task(
            description=description,
            expected_output=expected_output,
            agent=agent
        )

        crew = Crew(
            agents=[agent],
            tasks=[task],
            process=Process.sequential,
            verbose=False
        )

        result = crew.kickoff()
        return str(result).strip()

    class TicketState(BaseModel):
        ticket_id: str = ""
        customer_name: str = ""
        ticket: str = ""
        category: str = ""
        selected_handler: str = ""
        handler_result: str = ""
        resolution: str = ""

    class CustomerSupportFlow(Flow[TicketState]):

        @start()
        def receive_ticket(self):
            self.state.ticket_id = ticket_input["ticket_id"]
            self.state.customer_name = ticket_input["customer_name"]
            self.state.ticket = ticket_input["message"]

            return self.state.ticket

        @listen(receive_ticket)
        def categorize_ticket(self, ticket):

            label = run_agent_task(
                categorizer,
                description=(
                    "Classify the support ticket into exactly one label: "
                    "billing, account_access, or other.\n\n"
                    f"Ticket: {ticket}\n\n"
                    "Rules:\n"
                    "- billing: payments, charges, invoices, refunds, subscriptions.\n"
                    "- account_access: login, password, authentication, access.\n"
                    "- other: technical problems and feature requests.\n"
                    "Return only the category label."
                ),
                expected_output=(
                    "Exactly one label: billing, account_access, or other."
                )
            )

            normalized = label.lower().strip().replace("-", "_")
            valid_labels = {"billing", "account_access", "other"}

            if normalized.strip(" .`'\"") not in valid_labels:
                raise ValueError(
                    f"Categorizer returned an invalid label: {label!r}"
                )

            self.state.category = normalized.strip(" .`'\"")
            return self.state.category

        @router(categorize_ticket)
        def route_by_category(self, category):

            routes = {
                "billing": "billing",
                "account_access": "account_access",
                "other": "other"
            }

            if category not in routes:
                raise ValueError(f"Unsupported route: {category}")

            return routes[category]

        @listen("billing")
        def handle_billing(self):

            self.state.selected_handler = "handle_billing"

            self.state.handler_result = run_agent_task(
                billing_handler,
                description=(
                    f"Ticket ID: {self.state.ticket_id}\n"
                    f"Customer: {self.state.customer_name}\n"
                    f"Ticket: {self.state.ticket}\n\n"
                    "Analyze this billing issue. Give the likely issue, "
                    "safe next steps and information needed to investigate. "
                    "Do not claim to have accessed a payment system "
                    "or processed a refund."
                ),
                expected_output=(
                    "Billing assessment and recommended next steps."
                )
            )

            return self.state.handler_result

        @listen("account_access")
        def handle_access(self):

            self.state.selected_handler = "handle_access"

            self.state.handler_result = run_agent_task(
                access_handler,
                description=(
                    f"Ticket ID: {self.state.ticket_id}\n"
                    f"Customer: {self.state.customer_name}\n"
                    f"Ticket: {self.state.ticket}\n\n"
                    "Diagnose the account-access issue and provide "
                    "safe, step-by-step troubleshooting. Never request "
                    "passwords or authentication codes."
                ),
                expected_output=(
                    "Account-access diagnosis and safe next steps."
                )
            )

            return self.state.handler_result

        @listen("other")
        def handle_other(self):

            self.state.selected_handler = "handle_other"

            self.state.handler_result = run_agent_task(
                other_handler,
                description=(
                    f"Ticket ID: {self.state.ticket_id}\n"
                    f"Customer: {self.state.customer_name}\n"
                    f"Ticket: {self.state.ticket}\n\n"
                    "Analyze this technical or feature-related request. "
                    "Suggest practical steps and explain when escalation "
                    "or additional information is needed."
                ),
                expected_output=(
                    "Technical assessment and recommended next steps."
                )
            )

            return self.state.handler_result

        @listen(or_(handle_billing, handle_access, handle_other))
        def resolve_ticket(self):

            self.state.resolution = run_agent_task(
                resolver,
                description=(
                    f"Ticket ID: {self.state.ticket_id}\n"
                    f"Customer: {self.state.customer_name}\n"
                    f"Original ticket: {self.state.ticket}\n"
                    f"Category: {self.state.category}\n"
                    f"Selected handler: {self.state.selected_handler}\n"
                    f"Handler findings:\n{self.state.handler_result}\n\n"
                    "Write the final customer-facing response. Include "
                    "acknowledgment, findings, practical next steps "
                    "and necessary limitations. Do not invent completed actions."
                ),
                expected_output=(
                    "A concise, polite, customer-facing resolution."
                )
            )

            return self.state.resolution

    support_flow = CustomerSupportFlow()
    support_flow.kickoff()

    state = support_flow.state

    if not state.resolution.strip():
        raise RuntimeError("Workflow finished without a resolution.")

    if state.category not in {
        "billing", "account_access", "other"
    }:
        raise RuntimeError("Invalid ticket category.")

    report = f"""CUSTOMER SUPPORT RESOLUTION
===========================

Ticket ID: {state.ticket_id}
Customer: {state.customer_name}
Original ticket: {state.ticket}
Category: {state.category}
Selected handler: {state.selected_handler}

Handler findings:
{state.handler_result}

Final resolution:
{state.resolution}
"""

    return report


@app.post("/agent5", response_model=AgentResponse)
async def agent5_customer_support(request: AgentRequest):

    try:
        data = json.loads(request.input)

        if not isinstance(data, dict):
            raise ValueError("Input must be a JSON object.")

        ticket_id = str(data.get("ticket_id", "")).strip()
        customer_name = str(data.get("customer_name", "")).strip()
        message = str(data.get("message", "")).strip()

        if not ticket_id:
            raise ValueError("ticket_id is required.")

        if not customer_name:
            raise ValueError("customer_name is required.")

        if not message:
            raise ValueError("The ticket message cannot be empty.")

        ticket_input = {
            "ticket_id": ticket_id,
            "customer_name": customer_name,
            "message": message
        }

        # The original Flow uses synchronous Crew kickoff.
        # Run the complete Flow in a worker thread to avoid
        # conflicts with FastAPI's running event loop.
        report = await asyncio.to_thread(
            run_customer_support,
            ticket_input
        )

        return {"output": report}

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail=(
                'Agent 5 expects JSON text inside input: '
                'ticket_id, customer_name and message.'
            )
        )

    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 5 failed: {str(exc)}"
        )



# ==========================================
# PROJECT 6: RESUME SCREENING
# ==========================================

import base64
import csv
import io
import re

from pypdf import PdfReader
from docx import Document
from crewai.tools import tool


def extract_resume_text(filepath):

    path = Path(filepath)

    if not path.is_file():
        raise ValueError(f"Resume not found: {path.name}")

    extension = path.suffix.lower()

    if extension == ".pdf":
        reader = PdfReader(str(path))
        text = "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    elif extension == ".txt":
        text = path.read_text(
            encoding="utf-8",
            errors="replace"
        )

    elif extension == ".docx":
        document = Document(str(path))
        text = "\n".join(
            paragraph.text
            for paragraph in document.paragraphs
        )

    else:
        raise ValueError(
            f"Unsupported resume format: {extension}"
        )

    text = text.strip()

    if not text:
        raise ValueError(
            f"No text could be extracted from {path.name}. "
            "Scanned PDFs may require OCR."
        )

    return text[:50000]


def extract_screening_json(response_text):

    text_value = str(response_text).strip()

    text_value = re.sub(
        r"^```(?:json)?\s*",
        "",
        text_value
    )

    text_value = re.sub(
        r"\s*```$",
        "",
        text_value
    )

    match = re.search(
        r"\{.*\}",
        text_value,
        flags=re.DOTALL
    )

    if not match:
        raise ValueError(
            "No JSON object found in screening response."
        )

    return json.loads(match.group(0))


async def run_resume_screening(
    job_title,
    job_description,
    resume_paths
):

    llm = LLM(
        model="gemini/gemini-3.1-flash-lite",
        api_key=GEMINI_API_KEY,
        temperature=0.1
    )

    # The tool can read only the resumes in this request.
    allowed_paths = {
        str(Path(p).resolve()) for p in resume_paths
    }

    @tool("read_resume")
    def read_resume(filepath: str) -> str:
        """Read actual text from an uploaded PDF, TXT or DOCX resume."""

        resolved = str(Path(filepath).resolve())

        if resolved not in allowed_paths:
            return "ERROR: This resume path is not authorized."

        try:
            return extract_resume_text(resolved)
        except Exception as exc:
            return (
                f"ERROR: Could not read resume: "
                f"{type(exc).__name__}: {exc}"
            )

    load_resumes_agent = Agent(
        role="Resume File Reader",
        goal=(
            "Read the supplied resume file and pass its actual "
            "contents to the scoring stage."
        ),
        backstory=(
            "You are a careful document-processing assistant. "
            "Read resumes using the provided file-reading tool. "
            "Never invent missing resume details."
        ),
        tools=[read_resume],
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=3
    )

    score_resume_agent = Agent(
        role="Resume Screening Specialist",
        goal=(
            "Score each resume fairly against the supplied "
            "job description on a 0-10 scale."
        ),
        backstory=(
            "Evaluate candidates using relevant skills, projects, "
            "work experience and evidence of qualifications. "
            "Use the same rubric for every candidate. "
            "Never infer unsupported skills."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=3
    )

    summary_crew_agent = Agent(
        role="Shortlisted Candidate Summarizer",
        goal=(
            "Summarize the candidate's job-related strengths "
            "and skill gaps."
        ),
        backstory=(
            "Prepare concise, evidence-based recruiter summaries. "
            "Distinguish demonstrated skills from missing evidence."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=3
    )

    draft_rejection_agent = Agent(
        role="Candidate Communication Assistant",
        goal="Draft a respectful rejection email.",
        backstory=(
            "Write professional and empathetic recruitment "
            "communications. Never invent a rejection reason "
            "or disparage a candidate."
        ),
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=3
    )

    results = []

    for index, resume_path in enumerate(resume_paths, start=1):

        record = {
            "filename": Path(resume_path).name,
            "score": "",
            "decision": "ERROR",
            "strengths": "",
            "gaps": "",
            "rejection_email": "",
            "branch_output": "",
            "error": ""
        }

        try:
            # STAGE 1: Read the actual resume.
            load_task = Task(
                description=(
                    "Read the resume at this exact filepath using "
                    f"the read_resume tool: {resume_path}\n\n"
                    "Return the extracted resume text faithfully. "
                    "Do not summarize, score or invent content."
                ),
                expected_output=(
                    "Actual extracted resume text."
                ),
                agent=load_resumes_agent
            )

            # STAGE 2: Score the resume.
            score_task = Task(
                description=f"""
                Evaluate this resume for the following job.

                JOB TITLE:
                {job_title}

                JOB DESCRIPTION:
                {job_description}

                Use the same rubric for every candidate:

                - Required technical skills: 0-4 points
                - Relevant projects or work experience: 0-3 points
                - Evidence of practical problem-solving: 0-2 points
                - Other directly job-relevant evidence: 0-1 point

                Give an integer score from 0 to 10.

                Award points only for evidence in the resume.
                Do not score based on protected characteristics,
                name, photo, age, gender, religion or ethnicity.
                Missing evidence is not proof of inability.

                Return ONLY a JSON object:
                {{
                  "score": 0,
                  "strengths": ["..."],
                  "gaps": ["..."],
                  "reasoning": "..."
                }}

                The score must be a whole number from 0 to 10.
                Strengths and gaps must be evidence-based.
                """,
                expected_output=(
                    "Valid JSON containing score, strengths, "
                    "gaps and reasoning."
                ),
                agent=score_resume_agent,
                context=[load_task]
            )

            screening_crew = Crew(
                agents=[
                    load_resumes_agent,
                    score_resume_agent
                ],
                tasks=[
                    load_task,
                    score_task
                ],
                process=Process.sequential,
                verbose=False
            )

            score_result = await screening_crew.kickoff_async()

            score_data = extract_screening_json(
                str(score_result)
            )

            score = score_data.get("score")

            if (
                isinstance(score, bool)
                or not isinstance(score, (int, float))
                or not float(score).is_integer()
                or not 0 <= score <= 10
            ):
                raise ValueError(
                    "Score must be a whole number from 0 to 10."
                )

            score = int(score)

            strengths = score_data.get("strengths", [])
            gaps = score_data.get("gaps", [])

            if not isinstance(strengths, list):
                raise ValueError("Strengths must be a JSON list.")

            if not isinstance(gaps, list):
                raise ValueError("Gaps must be a JSON list.")

            record["score"] = score
            record["strengths"] = "; ".join(
                str(x) for x in strengths
            )
            record["gaps"] = "; ".join(
                str(x) for x in gaps
            )

            # STAGE 3: Apply the original threshold.
            if score >= 7:

                record["decision"] = "SHORTLIST"

                branch_task = Task(
                    description=f"""
                    Prepare a recruiter-facing summary for:
                    {record['filename']}

                    Job: {job_title}
                    Score: {score}/10

                    Strengths: {record['strengths']}
                    Gaps: {record['gaps']}

                    Summarize job-related strengths and gaps.
                    Use only the evidence supplied.
                    Do not invent qualifications.
                    """,
                    expected_output=(
                        "Concise recruiter summary of strengths and gaps."
                    ),
                    agent=summary_crew_agent
                )

                branch_crew = Crew(
                    agents=[summary_crew_agent],
                    tasks=[branch_task],
                    process=Process.sequential,
                    verbose=False
                )

                branch_result = await branch_crew.kickoff_async()

                record["branch_output"] = str(branch_result)

            else:

                record["decision"] = "REJECT_DRAFT"

                branch_task = Task(
                    description=f"""
                    Draft a polite rejection email for the applicant
                    associated with {record['filename']}.

                    Job: {job_title}
                    Screening score: {score}/10

                    Keep the message professional, respectful and brief.
                    Do not invent the applicant's name, email address
                    or a specific rejection reason.

                    Use a generic greeting if the name is unknown.
                    Draft only. Do not send the email.
                    """,
                    expected_output=(
                        "Complete, polite rejection email draft."
                    ),
                    agent=draft_rejection_agent
                )

                branch_crew = Crew(
                    agents=[draft_rejection_agent],
                    tasks=[branch_task],
                    process=Process.sequential,
                    verbose=False
                )

                branch_result = await branch_crew.kickoff_async()

                record["rejection_email"] = str(branch_result)
                record["branch_output"] = str(branch_result)

        except Exception as exc:
            record["error"] = (
                f"{type(exc).__name__}: {exc}"
            )

        results.append(record)

    # STAGE 4: Merge both branches into a CSV report.
    fieldnames = [
        "filename",
        "score",
        "decision",
        "strengths",
        "gaps",
        "rejection_email",
        "branch_output",
        "error"
    ]

    csv_buffer = io.StringIO()

    writer = csv.DictWriter(
        csv_buffer,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for record in results:
        writer.writerow({
            key: record.get(key, "")
            for key in fieldnames
        })

    csv_report = csv_buffer.getvalue()

    shortlist_count = sum(
        r["decision"] == "SHORTLIST" for r in results
    )

    rejection_count = sum(
        r["decision"] == "REJECT_DRAFT" for r in results
    )

    error_count = sum(
        r["decision"] == "ERROR" for r in results
    )

    return (
        "RESUME SCREENING REPORT\n"
        "=======================\n\n"
        f"Job Title: {job_title}\n"
        f"Total Resumes: {len(results)}\n"
        f"Shortlisted: {shortlist_count}\n"
        f"Rejection Drafts: {rejection_count}\n"
        f"Errors: {error_count}\n\n"
        "CSV RESULTS:\n\n"
        "```csv\n"
        f"{csv_report}"
        "```\n"
    )


@app.post("/agent6", response_model=AgentResponse)
async def agent6_resume_screening(request: AgentRequest):

    try:
        data = json.loads(request.input)

        if not isinstance(data, dict):
            raise ValueError("Input must be a JSON object.")

        job_title = str(
            data.get("job_title", "")
        ).strip()

        job_description = str(
            data.get("job_description", "")
        ).strip()

        resumes = data.get("resumes")

        if not job_title:
            raise ValueError("job_title is required.")

        if not job_description:
            raise ValueError("job_description is required.")

        if not isinstance(resumes, list) or not resumes:
            raise ValueError(
                "Provide at least one resume in the resumes list."
            )

        if len(resumes) > 20:
            raise ValueError(
                "A maximum of 20 resumes is allowed per request."
            )

        with tempfile.TemporaryDirectory() as temp_dir:

            resume_paths = []
            seen_names = set()

            for index, resume in enumerate(resumes, start=1):

                if not isinstance(resume, dict):
                    raise ValueError(
                        "Each resume must be a JSON object."
                    )

                filename = Path(
                    str(resume.get("filename", ""))
                ).name

                content_base64 = resume.get("content_base64")

                if not filename or filename in {".", ".."}:
                    raise ValueError(
                        "Every resume needs a valid filename."
                    )

                extension = Path(filename).suffix.lower()

                if extension not in {".pdf", ".txt", ".docx"}:
                    raise ValueError(
                        f"Unsupported resume format: {filename}"
                    )

                if filename in seen_names:
                    raise ValueError(
                        f"Duplicate resume filename: {filename}"
                    )

                seen_names.add(filename)

                if not isinstance(content_base64, str):
                    raise ValueError(
                        f"Missing base64 content for {filename}."
                    )

                try:
                    file_bytes = base64.b64decode(
                        content_base64,
                        validate=True
                    )
                except Exception:
                    raise ValueError(
                        f"Invalid base64 content for {filename}."
                    )

                if not file_bytes:
                    raise ValueError(
                        f"The resume {filename} is empty."
                    )

                if len(file_bytes) > 5 * 1024 * 1024:
                    raise ValueError(
                        f"{filename} exceeds the 5 MB limit."
                    )

                destination = (
                    Path(temp_dir) / f"{index}_{filename}"
                )

                destination.write_bytes(file_bytes)

                resume_paths.append(str(destination))

            result = await run_resume_screening(
                job_title,
                job_description,
                resume_paths
            )

            return {"output": result}

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail=(
                'Agent 6 expects JSON text inside input with '
                'job_title, job_description and resumes.'
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 6 failed: {str(exc)}"
        )



# ==========================================
# PROJECT 7: ISSUE CLASSIFICATION & BUG TRIAGE
# ==========================================

from datetime import datetime, timezone
from crewai.tools import tool


def parse_issue_label(raw_result):

    raw = str(raw_result).strip()

    start = raw.find("{")
    end = raw.rfind("}")

    if start == -1 or end <= start:
        raise ValueError(
            f"Classifier did not return valid JSON: {raw}"
        )

    parsed = json.loads(raw[start:end + 1])

    label = str(
        parsed.get("label", "")
    ).strip().lower()

    if label not in {"bug", "feature", "question"}:
        raise ValueError(
            f"Invalid issue label returned: {label!r}"
        )

    return label


async def run_issue_triage(issue_title, issue_body, docs_text):

    llm = LLM(
        model="gemini/gemini-3.1-flash-lite",
        api_key=GEMINI_API_KEY,
        temperature=0.2
    )

    # Documentation tool uses only the documentation
    # supplied in the current API request.
    @tool("Documentation Lookup")
    def documentation_lookup(query: str) -> str:
        """Retrieve supplied product documentation to answer a user question."""

        if not docs_text.strip():
            return (
                "No documentation was supplied. "
                "Do not invent product-specific facts."
            )

        return (
            f"User question: {query}\n\n"
            f"Available documentation:\n{docs_text}"
        )

    # ------------------------------------------
    # AGENTS
    # ------------------------------------------

    classifier_agent = Agent(
        role="Issue Classification Specialist",
        goal=(
            "Classify each incoming issue as bug, feature, or question."
        ),
        backstory=(
            "You analyze issue titles and descriptions carefully. "
            "A bug describes unexpected or broken behavior. "
            "A feature requests new or improved functionality. "
            "A question asks for information or clarification."
        ),
        llm=llm,
        allow_delegation=False,
        max_iter=3,
        verbose=False
    )

    bug_agent = Agent(
        role="Bug Triage Specialist",
        goal="Assess bug severity and recommend investigation steps.",
        backstory=(
            "You are an experienced QA engineer. You assess impact, "
            "identify reproducible symptoms, and recommend practical "
            "debugging and resolution steps without claiming an "
            "unverified fix."
        ),
        llm=llm,
        allow_delegation=False,
        max_iter=3,
        verbose=False
    )

    feature_agent = Agent(
        role="Feature Requirements Specialist",
        goal="Turn feature requests into clear user stories.",
        backstory=(
            "You help product teams translate requests into actionable "
            "user stories with acceptance criteria."
        ),
        llm=llm,
        allow_delegation=False,
        max_iter=3,
        verbose=False
    )

    answer_agent = Agent(
        role="Documentation Support Specialist",
        goal="Answer product questions using supplied documentation.",
        backstory=(
            "You provide concise, accurate answers based on available "
            "documentation. You explicitly disclose when the "
            "documentation does not contain the answer."
        ),
        tools=[documentation_lookup],
        llm=llm,
        allow_delegation=False,
        max_iter=3,
        verbose=False
    )

    reply_agent = Agent(
        role="Issue Reply Publisher",
        goal="Prepare the final issue label and specialist comment.",
        backstory=(
            "You format the selected specialist's findings into a clear, "
            "professional reply. You preserve the classification and "
            "do not add unsupported technical claims."
        ),
        llm=llm,
        allow_delegation=False,
        max_iter=2,
        verbose=False
    )

    # ------------------------------------------
    # TASK 1: CLASSIFICATION
    # ------------------------------------------

    classification_task = Task(
        description="""
        Classify the following issue into exactly one category:
        bug, feature, or question.

        Issue title:
        {issue_title}

        Issue body:
        {issue_body}

        Rules:
        - bug: broken, failing, or unexpected existing behavior.
        - feature: request for new or enhanced functionality.
        - question: request for explanation or information.

        Return ONLY valid JSON in this exact shape:
        {{"label": "bug"}}

        The label must be lowercase and must be one of:
        bug, feature, question.
        """,
        expected_output='JSON such as {"label": "bug"}',
        agent=classifier_agent
    )

    classifier_crew = Crew(
        agents=[classifier_agent],
        tasks=[classification_task],
        process=Process.sequential,
        verbose=False
    )

    classification_result = await classifier_crew.kickoff_async(
        inputs={
            "issue_title": issue_title,
            "issue_body": issue_body
        }
    )

    issue_label = parse_issue_label(classification_result)

    # ------------------------------------------
    # TASK 2: SPECIALIST ROUTING
    # ------------------------------------------

    if issue_label == "bug":

        specialist_task = Task(
            description="""
            Review this bug report.

            Title: {issue_title}
            Body: {issue_body}

            Provide:
            1. Severity: Critical, High, Medium, or Low,
               with a brief rationale.
            2. Observed behavior and expected behavior.
            3. Steps to reproduce based only on available evidence.
            4. Recommended investigation and next steps.

            Do not claim that you reproduced the issue or fixed it.
            Clearly identify any missing information.
            """,
            expected_output="A structured bug triage assessment.",
            agent=bug_agent
        )

        specialist_crew = Crew(
            agents=[bug_agent],
            tasks=[specialist_task],
            process=Process.sequential,
            verbose=False
        )

    elif issue_label == "feature":

        specialist_task = Task(
            description="""
            Convert this feature request into a user story.

            Title: {issue_title}
            Body: {issue_body}

            Include:
            1. User story in the format:
               As a..., I want..., so that...
            2. Acceptance criteria.
            3. Important assumptions or clarification questions.

            Do not invent requirements as if they were confirmed.
            """,
            expected_output=(
                "A user story with testable acceptance criteria."
            ),
            agent=feature_agent
        )

        specialist_crew = Crew(
            agents=[feature_agent],
            tasks=[specialist_task],
            process=Process.sequential,
            verbose=False
        )

    else:

        specialist_task = Task(
            description="""
            Answer the user's question using the supplied documentation.

            Title: {issue_title}
            Body: {issue_body}

            Documentation:
            {documentation}

            Use the Documentation Lookup tool to check relevant
            information.

            If the documentation does not support an answer,
            state that clearly.
            Do not invent product-specific facts.
            """,
            expected_output=(
                "A documentation-grounded support answer."
            ),
            agent=answer_agent
        )

        specialist_crew = Crew(
            agents=[answer_agent],
            tasks=[specialist_task],
            process=Process.sequential,
            verbose=False
        )

    specialist_result = await specialist_crew.kickoff_async(
        inputs={
            "issue_title": issue_title,
            "issue_body": issue_body,
            "documentation": docs_text
        }
    )

    # ------------------------------------------
    # TASK 3: FINAL REPLY
    # ------------------------------------------

    final_reply_task = Task(
        description="""
        Prepare the final triage reply.

        Issue title: {issue_title}
        Issue body: {issue_body}
        Selected label: {issue_label}

        Specialist findings:
        {specialist_result}

        Return a clear result with these sections:

        Issue Label: <bug, feature, or question>

        Comment: <the selected specialist's findings in readable form>

        Preserve the specialist's meaning.
        Do not add claims or imply that a ticketing system was updated.
        This task generates a reply draft.
        """,
        expected_output=(
            "A final reply draft containing the issue label and comment."
        ),
        agent=reply_agent
    )

    final_crew = Crew(
        agents=[reply_agent],
        tasks=[final_reply_task],
        process=Process.sequential,
        verbose=False
    )

    final_result = await final_crew.kickoff_async(
        inputs={
            "issue_title": issue_title,
            "issue_body": issue_body,
            "issue_label": issue_label,
            "specialist_result": str(specialist_result)
        }
    )

    final_reply = str(final_result).strip()

    if not final_reply:
        raise ValueError("The final reply is empty.")

    # ------------------------------------------
    # FINAL JSON OUTPUT
    # ------------------------------------------

    output_data = {
        "issue_title": issue_title,
        "issue_label": issue_label,
        "specialist_result": str(specialist_result),
        "final_reply": final_reply,
        "generated_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "model": "gemini-3.1-flash-lite"
    }

    return json.dumps(
        output_data,
        indent=2,
        ensure_ascii=False
    )


# ------------------------------------------
# FASTAPI ENDPOINT
# ------------------------------------------

@app.post("/agent7", response_model=AgentResponse)
async def agent7_issue_triage(request: AgentRequest):

    try:
        data = json.loads(request.input)

        if not isinstance(data, dict):
            raise ValueError("Input must be a JSON object.")

        issue_title = str(
            data.get("issue_title", "")
        ).strip()

        issue_body = str(
            data.get("issue_body", "")
        ).strip()

        docs_text = str(
            data.get("docs_text", "")
        ).strip()

        if not issue_title:
            raise ValueError("issue_title is required.")

        if not issue_body:
            raise ValueError("issue_body is required.")

        result = await run_issue_triage(
            issue_title,
            issue_body,
            docs_text
        )

        return {"output": result}

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail=(
                "Agent 7 expects JSON text inside input with "
                "issue_title, issue_body and optional docs_text."
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 7 failed: {str(exc)}"
        )



# ==========================================
# PROJECT 8: ARTICLE REPURPOSING
# ==========================================

import re
from urllib.parse import urlparse
from crewai_tools import ScrapeWebsiteTool


async def run_article_repurposing(
    mode,
    article_text="",
    article_url=""
):

    # ------------------------------------------
    # STAGE 1: LOAD THE ARTICLE
    # ------------------------------------------

    if mode == "text":
        article = article_text.strip()

    elif mode == "url":

        if not article_url:
            raise ValueError("An article URL is required.")

        parsed = urlparse(article_url)

        if (
            parsed.scheme not in {"http", "https"}
            or not parsed.netloc
        ):
            raise ValueError(
                "Provide a valid HTTP or HTTPS article URL."
            )

        scraper = ScrapeWebsiteTool()

        article = await asyncio.to_thread(
            scraper.run,
            website_url=article_url
        )

        article = str(article).strip()

    else:
        raise ValueError(
            "mode must be either 'text' or 'url'."
        )

    if len(article) < 100:
        raise ValueError(
            "The article is empty or too short. "
            "Provide at least 100 characters of article content."
        )

    # ------------------------------------------
    # STAGE 2: CONFIGURE GEMINI
    # ------------------------------------------

    llm = LLM(
        model="gemini/gemini-3.1-flash-lite",
        api_key=GEMINI_API_KEY,
        temperature=0.3
    )

    # ------------------------------------------
    # STAGE 3: EXTRACT KEY POINTS
    # ------------------------------------------

    prompt = f"""
    You are an article analysis assistant.

    Extract the important information from the article below.
    Preserve the original meaning and do not invent facts,
    statistics, quotations, or references.

    Return:
    1. Main topic
    2. Central argument
    3. Five to eight key points
    4. Important supporting details
    5. Practical takeaways
    6. Any caveats or limitations in the source

    ARTICLE:
    {article[:30000]}
    """

    extracted_result = await asyncio.to_thread(
        llm.call,
        prompt
    )

    extract_points = str(extracted_result).strip()

    if len(extract_points) < 50:
        raise ValueError(
            "Key-point extraction returned insufficient content."
        )

    # ------------------------------------------
    # STAGE 4: CREATE THREE SPECIALIZED AGENTS
    # ------------------------------------------

    linkedin_agent = Agent(
        role="LinkedIn Content Writer",
        goal=(
            "Transform the source article into a compelling "
            "professional LinkedIn post."
        ),
        backstory=(
            "You are a professional LinkedIn writer who creates "
            "useful, credible posts for a professional audience. "
            "You preserve source meaning, use a strong hook, "
            "and avoid unsupported claims."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    twitter_agent = Agent(
        role="Twitter Thread Writer",
        goal=(
            "Turn the source article into a coherent six-tweet thread."
        ),
        backstory=(
            "You specialize in concise social writing. Each tweet "
            "should be easy to understand, and the six tweets should "
            "form one logical sequence without distorting the source."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    newsletter_agent = Agent(
        role="Newsletter Writer",
        goal=(
            "Create a newsletter introduction followed by "
            "three useful bullet points."
        ),
        backstory=(
            "You are an editorial newsletter writer. You make complex "
            "ideas accessible, retain the source's main message, "
            "and write in a clear, reader-friendly style."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    # ------------------------------------------
    # STAGE 5: DEFINE THREE TASKS
    # ------------------------------------------

    linkedin_task = Task(
        description="""
        Using the extracted article points below, write one LinkedIn post.

        Requirements:
        - Aim for approximately 150 words.
        - Start with a strong, relevant hook.
        - Explain the key insight in a professional, engaging tone.
        - Include a practical takeaway.
        - Use only claims supported by the source points.
        - Do not include commentary about your writing process.

        EXTRACTED POINTS:
        {extract_points}
        """,
        expected_output=(
            "One polished LinkedIn post of approximately 150 words."
        ),
        agent=linkedin_agent
    )

    twitter_task = Task(
        description="""
        Using the extracted article points below, write a thread of
        exactly six numbered tweets.

        Requirements:
        - Label them 1/6 through 6/6.
        - Give the thread a clear beginning, progression, and conclusion.
        - Keep each tweet concise and suitable for Twitter/X.
        - Avoid unsupported facts, fabricated statistics, and fake quotes.
        - Do not add unrelated hashtags or filler.

        EXTRACTED POINTS:
        {extract_points}
        """,
        expected_output=(
            "A thread containing exactly six numbered tweets, "
            "labelled 1/6 to 6/6."
        ),
        agent=twitter_agent
    )

    newsletter_task = Task(
        description="""
        Using the extracted article points below, create a newsletter section.

        Requirements:
        - Begin with a short, engaging introduction.
        - Follow it with exactly three informative bullet points.
        - Make the content useful and easy to scan.
        - Preserve the source's meaning and do not invent claims.

        EXTRACTED POINTS:
        {extract_points}
        """,
        expected_output=(
            "A newsletter introduction followed by exactly three "
            "bullet points."
        ),
        agent=newsletter_agent
    )

    # ------------------------------------------
    # STAGE 6: CREATE THREE INDEPENDENT CREWS
    # ------------------------------------------

    linkedin_crew = Crew(
        agents=[linkedin_agent],
        tasks=[linkedin_task],
        process=Process.sequential,
        verbose=False
    )

    twitter_crew = Crew(
        agents=[twitter_agent],
        tasks=[twitter_task],
        process=Process.sequential,
        verbose=False
    )

    newsletter_crew = Crew(
        agents=[newsletter_agent],
        tasks=[newsletter_task],
        process=Process.sequential,
        verbose=False
    )

    inputs = {
        "extract_points": extract_points
    }

    # ------------------------------------------
    # STAGE 7: EXECUTE ALL THREE CREWS
    # ------------------------------------------

    async def run_one(crew, name):

        result = await asyncio.to_thread(
            crew.kickoff,
            inputs=inputs
        )

        content = str(result).strip()

        if not content:
            raise ValueError(
                f"{name} crew returned an empty result."
            )

        return content

    results = await asyncio.gather(
        run_one(linkedin_crew, "LinkedIn"),
        run_one(twitter_crew, "Twitter"),
        run_one(newsletter_crew, "Newsletter"),
        return_exceptions=True
    )

    names = [
        "LinkedIn",
        "Twitter",
        "Newsletter"
    ]

    failures = [
        f"{name}: {result}"
        for name, result in zip(names, results)
        if isinstance(result, BaseException)
    ]

    if failures:
        raise RuntimeError(
            "At least one content crew failed. "
            "Publishing has been stopped.\n"
            + "\n".join(failures)
        )

    outputs = dict(zip(names, results))

    # ------------------------------------------
    # STAGE 8: VALIDATE ALL OUTPUTS
    # ------------------------------------------

    required = {
        "LinkedIn",
        "Twitter",
        "Newsletter"
    }

    if set(outputs.keys()) != required:
        raise ValueError(
            "All three content outputs are required."
        )

    for name, content in outputs.items():

        if (
            not isinstance(content, str)
            or len(content.strip()) < 20
        ):
            raise ValueError(
                f"{name} output is missing or too short."
            )

    tweet_labels = re.findall(
        r"(?m)^\s*(?:Tweet\s*)?([1-6])\s*/\s*6\b",
        outputs["Twitter"]
    )

    if set(tweet_labels) != {
        "1", "2", "3", "4", "5", "6"
    }:
        raise ValueError(
            "Twitter thread must contain all six numbered tweets."
        )

    bullet_lines = [
        line for line in outputs["Newsletter"].splitlines()
        if re.match(r"^\s*[-*•]\s+", line)
    ]

    if len(bullet_lines) != 3:
        raise ValueError(
            "Newsletter must contain exactly three bullet points. "
            f"Found {len(bullet_lines)}."
        )

    # ------------------------------------------
    # STAGE 9: RETURN ALL THREE CONTENT PIECES
    # ------------------------------------------

    return (
        "ARTICLE REPURPOSING RESULTS\n"
        "===========================\n\n"
        "KEY POINTS EXTRACTED FROM ARTICLE:\n\n"
        f"{extract_points}\n\n"
        "1. LINKEDIN POST\n"
        "----------------\n"
        f"{outputs['LinkedIn']}\n\n"
        "2. TWITTER/X THREAD\n"
        "-------------------\n"
        f"{outputs['Twitter']}\n\n"
        "3. NEWSLETTER\n"
        "-------------\n"
        f"{outputs['Newsletter']}\n"
    )


# ------------------------------------------
# FASTAPI ENDPOINT
# ------------------------------------------

@app.post("/agent8", response_model=AgentResponse)
async def agent8_article_repurposing(request: AgentRequest):

    try:
        data = json.loads(request.input)

        if not isinstance(data, dict):
            raise ValueError("Input must be a JSON object.")

        mode = str(
            data.get("mode", "text")
        ).strip().lower()

        article_text = str(
            data.get("article_text", "")
        )

        article_url = str(
            data.get("article_url", "")
        ).strip()

        if mode not in {"text", "url"}:
            raise ValueError(
                "mode must be 'text' or 'url'."
            )

        if mode == "text" and not article_text.strip():
            raise ValueError(
                "article_text is required when mode is text."
            )

        if mode == "url" and not article_url:
            raise ValueError(
                "article_url is required when mode is url."
            )

        result = await run_article_repurposing(
            mode=mode,
            article_text=article_text,
            article_url=article_url
        )

        return {"output": result}

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail=(
                "Agent 8 expects JSON text inside input with "
                "mode and article_text or article_url."
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 8 failed: {str(exc)}"
        )



# ==========================================
# PROJECT 9: LEAD QUALIFICATION
# ==========================================

import csv
import re
import io

from pydantic import Field
from crewai_tools import ScrapeWebsiteTool
from crewai.flow.flow import Flow, start, listen, router, or_


def clean_lead_text(value):
    """Remove common Markdown formatting and normalize whitespace."""

    text_value = str(value or "")

    text_value = re.sub(
        r"\[([^\]]+)\]\((https?://[^)]+)\)",
        r"\1 (\2)",
        text_value
    )

    text_value = re.sub(
        r"(?m)^\s{0,3}#{1,6}\s*",
        "",
        text_value
    )

    text_value = re.sub(
        r"\*\*(.*?)\*\*",
        r"\1",
        text_value
    )

    text_value = re.sub(
        r"__(.*?)__",
        r"\1",
        text_value
    )

    text_value = re.sub(
        r"`([^`]+)`",
        r"\1",
        text_value
    )

    text_value = re.sub(
        r"[ \t]+",
        " ",
        text_value
    )

    text_value = re.sub(
        r"\n{3,}",
        "\n\n",
        text_value
    )

    return text_value.strip()


async def run_lead_qualification(
    lead_name,
    website,
    test_label_override=None
):

    # ------------------------------------------
    # STAGE 1: CONFIGURE MODEL AND TOOL
    # ------------------------------------------

    llm = LLM(
        model="gemini/gemini-3.1-flash-lite",
        api_key=GEMINI_API_KEY,
        temperature=0.2
    )

    scrape_tool = ScrapeWebsiteTool()

    # ------------------------------------------
    # STAGE 2: CREATE FIVE AGENTS
    # ------------------------------------------

    enrich_agent = Agent(
        role="Lead Enrichment Specialist",
        goal=(
            "Collect factual, relevant information about a "
            "prospective customer from its website."
        ),
        backstory=(
            "You research company websites carefully. You distinguish "
            "observed facts from missing information and never invent "
            "company details."
        ),
        tools=[scrape_tool],
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    scoring_agent = Agent(
        role="Lead Qualification Analyst",
        goal=(
            "Classify the enriched lead as exactly hot, warm, or cold."
        ),
        backstory=(
            "You evaluate buying intent, relevance, and available "
            "evidence. You use cautious, explainable criteria and "
            "flag insufficient evidence."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    outreach_agent = Agent(
        role="Sales Outreach Specialist",
        goal=(
            "Prepare a personalized first-contact email for a hot lead."
        ),
        backstory=(
            "You write concise, professional sales emails grounded "
            "in verified company information. You do not claim "
            "that an email was sent."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    nurture_agent = Agent(
        role="Lead Nurturing Specialist",
        goal=(
            "Prepare useful weekly educational tips for a warm lead."
        ),
        backstory=(
            "You create relevant, helpful educational content that "
            "develops interest without applying excessive sales pressure."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    archive_agent = Agent(
        role="Lead Archive Analyst",
        goal=(
            "Prepare a factual archive note for a cold lead without "
            "initiating outreach."
        ),
        backstory=(
            "You preserve lead details and explain why the lead may "
            "need reassessment later. You never create outreach "
            "emails for cold leads."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    # ------------------------------------------
    # STAGE 3: DEFINE FIVE TASKS
    # ------------------------------------------

    enrich_task = Task(
        description="""
        Research the lead's website.

        Lead: {lead_name}
        Website: {website}

        Use the website scraping tool to identify the organization's
        activities, products or services, target customers, and
        business signals.

        Separate verified facts from unknown information.
        Do not invent findings.
        """,
        expected_output=(
            "A factual research report with website observations "
            "and unavailable information."
        ),
        agent=enrich_agent
    )

    score_task = Task(
        description="""
        Classify this lead using the enrichment report.

        Lead: {lead_name}
        Website: {website}
        Research: {enrichment_report}

        Return these fields:

        LABEL: hot, warm, or cold
        REASON: evidence-based explanation
        CONFIDENCE: high, medium, or low

        HOT means strong evidence of relevant fit and buying intent.
        WARM means plausible fit but unclear buying intent.
        COLD means poor fit or insufficient evidence of relevance.

        Return exactly one valid label.
        Never invent buying intent.
        """,
        expected_output=(
            "LABEL, REASON, and CONFIDENCE with one valid classification."
        ),
        agent=scoring_agent
    )

    hot_task = Task(
        description="""
        Prepare a personalized first-contact email for this hot lead.

        Lead: {lead_name}
        Website: {website}
        Research: {enrichment_report}
        Qualification: {qualification}

        Include a subject, greeting, relevant value proposition,
        and polite call to action.

        Use supported facts only.
        Do not claim that the email was sent.
        Return readable plain text.
        """,
        expected_output="A subject line and personalized email draft.",
        agent=outreach_agent
    )

    warm_task = Task(
        description="""
        Prepare a weekly educational nurture plan for this warm lead.

        Lead: {lead_name}
        Website: {website}
        Research: {enrichment_report}
        Qualification: {qualification}

        Provide five useful weekly tips relevant to the available
        evidence.

        Do not claim that messages were sent or scheduled.
        Return readable plain text.
        """,
        expected_output="Five weekly tips with brief explanations.",
        agent=nurture_agent
    )

    cold_task = Task(
        description="""
        Prepare an archive note for this cold lead.

        Lead: {lead_name}
        Website: {website}
        Research: {enrichment_report}
        Qualification: {qualification}

        Include the lead identity, reason for archiving, and a
        future reassessment condition.

        Do not draft outreach or contact the lead.
        Return readable plain text.
        """,
        expected_output="A concise archive note with no outreach action.",
        agent=archive_agent
    )

    # ------------------------------------------
    # STAGE 4: CREATE FIVE CREWS
    # ------------------------------------------

    def make_crew(agent, task):
        return Crew(
            agents=[agent],
            tasks=[task],
            process=Process.sequential,
            verbose=False
        )

    enrichment_crew = make_crew(
        enrich_agent,
        enrich_task
    )

    scoring_crew = make_crew(
        scoring_agent,
        score_task
    )

    outreach_crew = make_crew(
        outreach_agent,
        hot_task
    )

    nurture_crew = make_crew(
        nurture_agent,
        warm_task
    )

    archive_crew = make_crew(
        archive_agent,
        cold_task
    )

    # ------------------------------------------
    # STAGE 5: DEFINE FLOW STATE
    # ------------------------------------------

    class LeadState(BaseModel):
        lead_name: str = ""
        website: str = ""
        enrichment_report: str = ""
        qualification: str = ""
        label: str = ""
        branch_result: str = ""
        routing_mode: str = "AI"
        final_record: dict = Field(default_factory=dict)

    # ------------------------------------------
    # STAGE 6: DEFINE LEAD QUALIFICATION FLOW
    # ------------------------------------------

    class LeadQualificationFlow(Flow[LeadState]):

        @start()
        def capture_lead(self):

            if not self.state.lead_name.strip():
                raise ValueError("Lead name is required.")

            if not self.state.website.startswith(
                ("http://", "https://")
            ):
                raise ValueError("A valid website URL is required.")

            return {
                "lead_name": self.state.lead_name,
                "website": self.state.website
            }

        @listen(capture_lead)
        def enrich_lead(self, _previous_output):

            result = enrichment_crew.kickoff(
                inputs={
                    "lead_name": self.state.lead_name,
                    "website": self.state.website
                }
            )

            self.state.enrichment_report = str(result)

            return self.state.enrichment_report

        @router(enrich_lead)
        def score_lead(self, _enrichment_output):

            result = scoring_crew.kickoff(
                inputs={
                    "lead_name": self.state.lead_name,
                    "website": self.state.website,
                    "enrichment_report": self.state.enrichment_report
                }
            )

            self.state.qualification = str(result)

            match = re.search(
                r"\bLABEL\s*:\s*(hot|warm|cold)\b",
                self.state.qualification,
                flags=re.IGNORECASE
            )

            if not match:
                raise ValueError(
                    "No valid label found in the scoring output. "
                    "Check the scoring crew's result and retry."
                )

            ai_label = match.group(1).lower()

            if test_label_override is None:
                self.state.label = ai_label
                self.state.routing_mode = "AI"

            else:
                self.state.label = test_label_override
                self.state.routing_mode = "TEST_OVERRIDE"

            return self.state.label

        @listen("hot")
        def hot_outreach(self):

            result = outreach_crew.kickoff(
                inputs={
                    "lead_name": self.state.lead_name,
                    "website": self.state.website,
                    "enrichment_report": self.state.enrichment_report,
                    "qualification": self.state.qualification
                }
            )

            self.state.branch_result = str(result)

            return self.state.branch_result

        @listen("warm")
        def warm_nurture(self):

            result = nurture_crew.kickoff(
                inputs={
                    "lead_name": self.state.lead_name,
                    "website": self.state.website,
                    "enrichment_report": self.state.enrichment_report,
                    "qualification": self.state.qualification
                }
            )

            self.state.branch_result = str(result)

            return self.state.branch_result

        @listen("cold")
        def cold_archive(self):

            result = archive_crew.kickoff(
                inputs={
                    "lead_name": self.state.lead_name,
                    "website": self.state.website,
                    "enrichment_report": self.state.enrichment_report,
                    "qualification": self.state.qualification
                }
            )

            self.state.branch_result = str(result)

            return self.state.branch_result

        @listen(or_(
            hot_outreach,
            warm_nurture,
            cold_archive
        ))
        def log_lead(self, _branch_output):

            record = {
                "name": self.state.lead_name,
                "website": self.state.website,
                "label": self.state.label,
                "routing_mode": self.state.routing_mode,
                "qualification": clean_lead_text(
                    self.state.qualification
                ),
                "enrichment_report": clean_lead_text(
                    self.state.enrichment_report
                ),
                "action_result": clean_lead_text(
                    self.state.branch_result
                )
            }

            self.state.final_record = record

            return record

    # ------------------------------------------
    # STAGE 7: RUN FLOW
    # ------------------------------------------

    flow = LeadQualificationFlow()

    await asyncio.to_thread(
        flow.kickoff,
        inputs={
            "lead_name": lead_name,
            "website": website
        }
    )

    record = flow.state.final_record

    if not record:
        raise RuntimeError(
            "Lead qualification flow did not produce a final record."
        )

    # ------------------------------------------
    # STAGE 8: GENERATE CSV IN MEMORY
    # ------------------------------------------

    csv_buffer = io.StringIO()

    fieldnames = [
        "name",
        "website",
        "label",
        "routing_mode",
        "qualification",
        "enrichment_report",
        "action_result"
    ]

    writer = csv.DictWriter(
        csv_buffer,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerow(record)

    csv_result = csv_buffer.getvalue()

    # ------------------------------------------
    # STAGE 9: RETURN RESULTS
    # ------------------------------------------

    return {
        "lead_name": record["name"],
        "website": record["website"],
        "label": record["label"],
        "routing_mode": record["routing_mode"],
        "qualification": record["qualification"],
        "enrichment_report": record["enrichment_report"],
        "branch_result": record["action_result"],
        "csv_report": csv_result
    }


# ------------------------------------------
# FASTAPI ENDPOINT
# ------------------------------------------

@app.post("/agent9", response_model=AgentResponse)
async def agent9_lead_qualification(request: AgentRequest):

    try:
        data = json.loads(request.input)

        if not isinstance(data, dict):
            raise ValueError("Input must be a JSON object.")

        lead_name = str(
            data.get("name", "")
        ).strip()

        website = str(
            data.get("website", "")
        ).strip()

        test_label_override = data.get(
            "test_label_override"
        )

        if not lead_name:
            raise ValueError("name is required.")

        if not website.startswith(("http://", "https://")):
            raise ValueError(
                "website must start with http:// or https://."
            )

        if test_label_override not in (
            None, "hot", "warm", "cold"
        ):
            raise ValueError(
                "test_label_override must be hot, warm, cold, "
                "or null."
            )

        result = await run_lead_qualification(
            lead_name,
            website,
            test_label_override
        )

        return {
            "output": json.dumps(
                result,
                indent=2,
                ensure_ascii=False
            )
        }

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail=(
                "Agent 9 expects JSON text inside input with "
                "name and website."
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 9 failed: {str(exc)}"
        )



# ==========================================
# PROJECT 10: RESEARCH AND REPORT WRITING
# WITH HUMAN APPROVAL
# ==========================================

import uuid
from datetime import datetime, timezone
from ddgs import DDGS
from crewai.tools import tool


# Pending reports are held until the reviewer approves them.
# Note: This in-memory store resets when the server restarts.
PENDING_REPORTS = {}


# ------------------------------------------
# STAGE 1: CREATE THE RESEARCH TOOL
# ------------------------------------------

@tool("DuckDuckGo Web Search")
def duckduckgo_search(query: str) -> str:
    """Search the web and return actual result titles, URLs and snippets."""

    if not query or not query.strip():
        return "Search query was empty."

    try:
        results = DDGS().text(
            query,
            max_results=5
        )

        cleaned = []

        for item in results:
            cleaned.append({
                "title": item.get("title", ""),
                "url": item.get("href", ""),
                "snippet": item.get("body", "")
            })

        if not cleaned:
            return (
                "No search results were returned. "
                "Do not invent search results or source URLs."
            )

        return json.dumps(
            cleaned,
            indent=2,
            ensure_ascii=False
        )

    except Exception as exc:
        return json.dumps({
            "error": f"{type(exc).__name__}: {exc}",
            "query": query,
            "instruction": (
                "Do not invent search results or source URLs."
            )
        }, ensure_ascii=False)


# ------------------------------------------
# STAGE 2: CREATE ALL SIX AGENTS
# ------------------------------------------

def create_report_agents():

    llm = LLM(
        model="gemini/gemini-3.1-flash-lite",
        api_key=GEMINI_API_KEY,
        temperature=0.2
    )

    researcher = Agent(
        role="Research Specialist",
        goal=(
            "Find relevant information and evidence for the requested report."
        ),
        backstory=(
            "You are a careful research specialist. You search for relevant "
            "information, distinguish evidence from speculation, and preserve "
            "the URLs of sources you actually find."
        ),
        llm=llm,
        tools=[duckduckgo_search],
        allow_delegation=False,
        verbose=False,
        max_iter=4
    )

    source_verifier = Agent(
        role="Source Verification Specialist",
        goal=(
            "Assess source relevance, evidence quality, and factual consistency."
        ),
        backstory=(
            "You critically examine research findings. You flag unsupported "
            "claims, weak evidence, missing dates, and conclusions that go "
            "beyond what the supplied sources establish. Never claim to have "
            "verified a source you could not inspect."
        ),
        llm=llm,
        tools=[duckduckgo_search],
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    research_analyst = Agent(
        role="Research Analyst",
        goal=(
            "Organize verified research into a useful, structured report brief."
        ),
        backstory=(
            "You synthesize research into key findings, evidence, caveats, "
            "and source URLs. Preserve uncertainty and identify information "
            "gaps instead of inventing missing facts."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    report_writer = Agent(
        role="Report Writer",
        goal=(
            "Produce a clear report tailored to the specified audience and purpose."
        ),
        backstory=(
            "You are a professional report writer. You turn research into a "
            "well-organized Markdown document with headings, explanations, "
            "evidence, and references. You do not fabricate citations."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    report_editor = Agent(
        role="Report Editor",
        goal=(
            "Improve the report's structure, clarity, consistency, and readability."
        ),
        backstory=(
            "You edit reports for clarity, logical flow, grammar, and audience fit. "
            "Preserve factual caveats and source URLs."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    revision_specialist = Agent(
        role="Report Revision Specialist",
        goal=(
            "Revise the report according to human reviewer's feedback."
        ),
        backstory=(
            "You revise drafts in response to specific reviewer comments. "
            "Address requested corrections, preserve valid evidence and "
            "citations, and return the entire revised report for another "
            "human review."
        ),
        llm=llm,
        allow_delegation=False,
        verbose=False,
        max_iter=3
    )

    agents = {
        "researcher": researcher,
        "source_verifier": source_verifier,
        "research_analyst": research_analyst,
        "report_writer": report_writer,
        "report_editor": report_editor,
        "revision_specialist": revision_specialist
    }

    return llm, agents


# ------------------------------------------
# STAGE 3: CREATE RESEARCH CREW
# ------------------------------------------

def make_research_crew(agents):

    research_task = Task(
        description="""
        Research the topic: {topic}

        Audience: {audience}
        Purpose: {purpose}

        Use the DuckDuckGo search tool to find relevant evidence.
        Search for multiple aspects of the topic.

        Return findings, dates where available, and actual source URLs.
        Clearly distinguish retrieved evidence from interpretation.
        """,
        expected_output=(
            "Research summary with key findings, source titles, URLs, "
            "search snippets, relevant dates, and evidence gaps."
        ),
        agent=agents["researcher"]
    )

    verification_task = Task(
        description="""
        Evaluate the research from the preceding task for relevance,
        source quality, consistency, and unsupported claims.

        Use search when needed to check important claims.
        Do not describe a source as fully verified based on a snippet alone.

        Preserve actual URLs and flag anything that remains uncertain.
        """,
        expected_output=(
            "Source assessment containing usable findings, URLs, limitations, "
            "questionable claims, and verification caveats."
        ),
        agent=agents["source_verifier"],
        context=[research_task]
    )

    analysis_task = Task(
        description="""
        Synthesize the preceding research and source assessment.

        Topic: {topic}
        Audience: {audience}
        Purpose: {purpose}

        Organize the information into:
        - Introduction
        - Key themes
        - Benefits
        - Risks
        - Practical implications
        - Conclusion
        - References where appropriate

        Do not invent evidence or citations.
        """,
        expected_output=(
            "Structured research brief with findings, supporting URLs, "
            "limitations, and a clear report outline."
        ),
        agent=agents["research_analyst"],
        context=[research_task, verification_task]
    )

    return Crew(
        agents=[
            agents["researcher"],
            agents["source_verifier"],
            agents["research_analyst"]
        ],
        tasks=[
            research_task,
            verification_task,
            analysis_task
        ],
        process=Process.sequential,
        verbose=False
    )


# ------------------------------------------
# STAGE 4: CREATE WRITING CREW
# ------------------------------------------

def make_writing_crew(agents):

    draft_task = Task(
        description="""
        Write a Markdown report using the research brief:

        {research_brief}

        Topic: {topic}
        Audience: {audience}
        Purpose: {purpose}
        Target length: {report_length}

        Include:
        - Descriptive title
        - Introduction
        - Organized sections
        - Conclusion
        - Source references

        Use only claims supported by the brief or clearly qualified
        general explanations.

        Preserve actual source URLs.
        Do not claim that this draft has been approved.
        """,
        expected_output=(
            "Complete Markdown report draft ready for editorial review."
        ),
        agent=agents["report_writer"]
    )

    editing_task = Task(
        description="""
        Edit the report from the preceding task.

        Improve grammar, clarity, organization, audience fit,
        and consistency.

        Preserve supported claims, source URLs, and uncertainty.

        Return the entire edited report in Markdown,
        not a summary of your edits.
        """,
        expected_output=(
            "Complete edited Markdown report including references."
        ),
        agent=agents["report_editor"],
        context=[draft_task]
    )

    return Crew(
        agents=[
            agents["report_writer"],
            agents["report_editor"]
        ],
        tasks=[
            draft_task,
            editing_task
        ],
        process=Process.sequential,
        verbose=False
    )


# ------------------------------------------
# STAGE 5: CREATE REVISION CREW
# ------------------------------------------

def make_revision_crew(agents):

    revision_task = Task(
        description="""
        Revise the current report using human feedback.

        CURRENT REPORT:
        {draft}

        HUMAN REVIEW FEEDBACK:
        {feedback}

        Apply the requested changes.
        Retain relevant source URLs.
        Avoid unsupported claims.

        Return the complete revised Markdown report.
        Do not mark the report as approved.
        """,
        expected_output=(
            "Complete revised Markdown report ready for another human review."
        ),
        agent=agents["revision_specialist"]
    )

    return Crew(
        agents=[agents["revision_specialist"]],
        tasks=[revision_task],
        process=Process.sequential,
        verbose=False
    )


# ------------------------------------------
# STAGE 6: GENERATE THE INITIAL REPORT
# ------------------------------------------

async def generate_research_report(
    topic,
    audience,
    purpose,
    report_length
):

    llm, agents = create_report_agents()

    research_crew = make_research_crew(agents)

    research_result = await asyncio.to_thread(
        research_crew.kickoff,
        inputs={
            "topic": topic,
            "audience": audience,
            "purpose": purpose
        }
    )

    research_brief = str(research_result).strip()

    if not research_brief:
        raise RuntimeError(
            "Research Crew returned an empty research brief."
        )

    writing_crew = make_writing_crew(agents)

    writing_result = await asyncio.to_thread(
        writing_crew.kickoff,
        inputs={
            "research_brief": research_brief,
            "topic": topic,
            "audience": audience,
            "purpose": purpose,
            "report_length": report_length
        }
    )

    draft = str(writing_result).strip()

    if not draft:
        raise RuntimeError(
            "Writing Crew returned an empty report."
        )

    return {
        "research_brief": research_brief,
        "draft": draft
    }


# ------------------------------------------
# STAGE 7: REVISE REPORT AFTER HUMAN FEEDBACK
# ------------------------------------------

async def revise_research_report(
    draft,
    feedback
):

    _, agents = create_report_agents()

    revision_crew = make_revision_crew(agents)

    result = await asyncio.to_thread(
        revision_crew.kickoff,
        inputs={
            "draft": draft,
            "feedback": feedback
        }
    )

    revised_draft = str(result).strip()

    if not revised_draft:
        raise RuntimeError(
            "Revision Crew returned an empty report."
        )

    return revised_draft


# ------------------------------------------
# STAGE 8: FASTAPI ENDPOINT
# ------------------------------------------

@app.post("/agent10", response_model=AgentResponse)
async def agent10_research_report(request: AgentRequest):

    try:
        data = json.loads(request.input)

        if not isinstance(data, dict):
            raise ValueError("Input must be a JSON object.")

        action = str(
            data.get("action", "generate")
        ).strip().lower()

        # ======================================
        # ACTION 1: GENERATE REPORT
        # ======================================

        if action == "generate":

            topic = str(
                data.get("topic", "")
            ).strip()

            audience = str(
                data.get("audience", "")
            ).strip()

            purpose = str(
                data.get("purpose", "")
            ).strip()

            report_length = str(
                data.get(
                    "report_length",
                    "Approximately 1000-1500 words"
                )
            ).strip()

            if not topic:
                raise ValueError("topic is required.")

            if not audience:
                raise ValueError("audience is required.")

            if not purpose:
                raise ValueError("purpose is required.")

            if len(topic) > 500:
                raise ValueError("topic is too long.")

            if len(audience) > 500:
                raise ValueError("audience is too long.")

            if len(purpose) > 2000:
                raise ValueError("purpose is too long.")

            if len(report_length) > 200:
                raise ValueError("report_length is too long.")

            if len(PENDING_REPORTS) >= 100:
                raise HTTPException(
                    status_code=503,
                    detail=(
                        "Too many pending reports. "
                        "Review existing reports before generating more."
                    )
                )

            generated = await generate_research_report(
                topic,
                audience,
                purpose,
                report_length
            )

            report_id = str(uuid.uuid4())

            PENDING_REPORTS[report_id] = {
                "topic": topic,
                "audience": audience,
                "purpose": purpose,
                "report_length": report_length,
                "research_brief": generated["research_brief"],
                "draft": generated["draft"],
                "revision_count": 0,
                "status": "AWAITING_APPROVAL",
                "created_at": datetime.now(
                    timezone.utc
                ).isoformat()
            }

            response_data = {
                "report_id": report_id,
                "status": "AWAITING_APPROVAL",
                "message": (
                    "Report generated and edited. "
                    "Human review is required before publication."
                ),
                "topic": topic,
                "revision_count": 0,
                "draft": generated["draft"],
                "next_action": (
                    "Send a second request with action='review', "
                    "the report_id, and decision='approve' or 'revise'."
                )
            }

            return {
                "output": json.dumps(
                    response_data,
                    indent=2,
                    ensure_ascii=False
                )
            }

        # ======================================
        # ACTION 2: HUMAN REVIEW
        # ======================================

        elif action == "review":

            report_id = str(
                data.get("report_id", "")
            ).strip()

            decision = str(
                data.get("decision", "")
            ).strip().lower()

            feedback = str(
                data.get("feedback", "")
            ).strip()

            if not report_id:
                raise ValueError("report_id is required.")

            if decision not in {"approve", "revise"}:
                raise ValueError(
                    "decision must be 'approve' or 'revise'."
                )

            report = PENDING_REPORTS.get(report_id)

            if report is None:
                raise HTTPException(
                    status_code=404,
                    detail=(
                        "Report not found. It may have already been "
                        "processed or the server may have restarted."
                    )
                )

            if report["status"] == "APPROVED":
                raise HTTPException(
                    status_code=409,
                    detail="This report has already been approved."
                )

            if decision == "approve":

                # Only an explicit human approval publishes the report.
                report["status"] = "APPROVED"

                report["approved_at"] = datetime.now(
                    timezone.utc
                ).isoformat()

                response_data = {
                    "report_id": report_id,
                    "status": "APPROVED",
                    "message": (
                        "Human approval received. "
                        "The final report is ready for publication."
                    ),
                    "revision_count": report["revision_count"],
                    "final_report": report["draft"]
                }

                return {
                    "output": json.dumps(
                        response_data,
                        indent=2,
                        ensure_ascii=False
                    )
                }

            # ----------------------------------
            # HUMAN REQUESTS REVISION
            # ----------------------------------

            if not feedback:
                raise ValueError(
                    "feedback is required when decision is 'revise'."
                )

            if len(feedback) > 5000:
                raise ValueError(
                    "Review feedback cannot exceed 5000 characters."
                )

            revised_draft = await revise_research_report(
                report["draft"],
                feedback
            )

            report["draft"] = revised_draft
            report["revision_count"] += 1
            report["status"] = "AWAITING_APPROVAL"

            response_data = {
                "report_id": report_id,
                "status": "AWAITING_APPROVAL",
                "message": (
                    "The report has been revised using human feedback. "
                    "Another human review is required."
                ),
                "revision_count": report["revision_count"],
                "feedback_applied": feedback,
                "revised_draft": revised_draft,
                "next_action": (
                    "Review this revised draft and send another "
                    "approve or revise request."
                )
            }

            return {
                "output": json.dumps(
                    response_data,
                    indent=2,
                    ensure_ascii=False
                )
            }

        else:
            raise ValueError(
                "action must be either 'generate' or 'review'."
            )

    except json.JSONDecodeError:
        raise HTTPException(
            status_code=400,
            detail=(
                "Agent 10 expects JSON text inside input. "
                "Use action='generate' or action='review'."
            )
        )

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc)
        )

    except HTTPException:
        raise

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Agent 10 failed: {type(exc).__name__}: {exc}"
        )
