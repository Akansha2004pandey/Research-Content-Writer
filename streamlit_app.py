from crewai import Agent, Task, Crew, LLM
from crewai_tools import SerperDevTool
from dotenv import load_dotenv
import streamlit as st
import os

load_dotenv()

st.set_page_config(page_title="Content Research Writer", layout="wide")
st.title("Content Research Writer using CrewAI")
st.markdown("""
This application demonstrates a multi-agent system using CrewAI to research and write an article on a specified topic.
""")

# Sidebar for topic input
st.sidebar.header("Input")
topic = st.sidebar.text_input("Enter a topic", value="Medical Industry using Generative AI")
run_button = st.sidebar.button("Generate Article")

if run_button and topic.strip():
    with st.spinner("Generating research and article..."):
        llm = LLM(
            model="gemini/gemini-2.0-flash",
            temperature=0.7,
        )
        tool = SerperDevTool(n=10)

        # Agent 1 - Research Analyst
        senior_research_analyst = Agent(
            role="Senior Research Analyst",
            goal=f"Conduct comprehensive research on the topic: {topic}, and provide a detailed report with key insights, trends, and statistics.",
            backstory="You are an expert research analyst with advanced web research skills."
                      " You excel at gathering, analyzing, and synthesizing information from diverse sources to produce comprehensive reports."
                      "You are skilled at distinguishing reliable sources from unreliable ones and have a keen eye for detail."
                      "fast-checking, cross referencing information, and identifying the key patterns and insights. You provide"
                      "well organized research briefs with proper citations and sources verification. Your analysis include "
                      "quantitative data, qualitative insights making complex information accessible and actionable.",
            allow_delegation=False,
            verbose=True,
            tools=[tool],
            llm=llm,
        )

        # Agent 2 - Content Writer
        content_writer = Agent(
            role="Content Writer",
            goal=f"Create a comprehensive and engaging article on the topic: {topic}, incorporating the research findings provided by the Senior Research Analyst.",
            backstory="You are a skilled content writer with expertise in crafting well-structured, informative, and engaging articles."
                      "You have a talent for transforming complex information into clear, concise, and compelling narratives that resonate with readers."
                      "You are adept at adapting your writing style to suit different audiences and purposes, ensuring that your content is both accessible and impactful."
                      "Your articles are well-researched, thoroughly edited, and optimized for readability, making them suitable for publication in reputable outlets.",
            allow_delegation=False,
            verbose=True,
            llm=llm,
        )

        # Research Task
        research_tasks = Task(
            description=(
                f"""
                1. Conduct a comprehensive literature research on the {topic} including:
                     - Recent development and news
                     - key industry trends and innovations
                     - expert opinions and analysis
                     - statistical data and market research reports
                2. Evaluate source credibility and fast check all information for accuracy.
                3. Compile findings into structured research brief.
                4. Provide proper citations and references for all sources used.
                """
            ),
            expected_output=(
                """
                A detailed research report on the topic, including key insights, trends, statistics, and properly cited sources.
                - executive summary of key findings
                - comprehensive analysis of current trends and developments
                - list of verified fact and statistics with citations
                - All citations and links to original sources
                - clear categories of main themes and patterns
                Please format with clear sections and bullet points for easy reference.
                """
            ),
            agent=senior_research_analyst,
        )

        # Content Writing Task
        writing_Task = Task(
            description=(
                """
                1. Review the research report provided by the Senior Research Analyst.  
                2. Create a well-structured article on the topic, incorporating key insights and data from the research.
                3. Ensure the article is engaging, informative, and accessible to a broad audience.
                4. Edit and proofread the article for clarity, coherence, and grammatical accuracy.
                5. Format the article for publication, including headings, subheadings, and bullet points where appropriate.
                """
            ),
            expected_output=(
                """
                A comprehensive article on the topic, ready for publication, including: 
                - An engaging introduction that captures the reader's attention
                - Well-organized sections covering key insights and data from the research
                - Clear and concise language that is easy to understand
                - Proper grammar, punctuation, and spelling
                - A conclusion that summarizes the main points and provides a call to action or final thought.
                Please format the article with appropriate headings and subheadings for readability.
                """
            ),
            agent=content_writer,
        )

        crew = Crew(
            agents=[senior_research_analyst, content_writer],
            tasks=[research_tasks, writing_Task],
            verbose=True,
        )

        crew_output = crew.kickoff(inputs={"topic": topic})

        # Display the output
        st.subheader("Generated Article")
        st.write(crew_output.raw)

        # Add download button
        st.download_button(
            label="Download Article",
            data=crew_output.raw,
            file_name=f"{topic.replace(' ', '_')}_article.txt",
        )
else:
    st.info("Enter a topic in the sidebar and click 'Generate Article' to begin.")


