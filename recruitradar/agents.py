"""The five specialized CrewAI agents.

Reasoning agents (Scorer, Interview Designer) run on Gemini; the rest run on Groq.
Each is a builder so the LLM (and its API key) is resolved at run time.
"""

from __future__ import annotations

from crewai import Agent

from .llm import drafting_llm, fast_llm, reasoning_llm


def build_jd_analyst() -> Agent:
    return Agent(
        role="Technical Recruiting Analyst",
        goal=(
            "Read a job description and extract a precise, structured hiring rubric: "
            "must-have skills, nice-to-have skills, minimum experience, and culture signals."
        ),
        backstory=(
            "You have screened thousands of roles and know how to separate genuine "
            "requirements from boilerplate. You never invent requirements that aren't in the JD."
        ),
        llm=fast_llm(),
        verbose=False,
    )


def build_resume_scorer() -> Agent:
    return Agent(
        role="Senior Resume Evaluator",
        goal=(
            "Judge how well a resume meets each hiring criterion on a 0-1 scale, and for "
            "every required skill cite VERBATIM evidence from the resume or mark it not found."
        ),
        backstory=(
            "You are a meticulous evaluator. You only credit a skill when the resume actually "
            "shows it, and you quote the exact supporting text. You never exaggerate or assume. "
            "If something is not in the resume, you say it is not there."
        ),
        llm=reasoning_llm(),
        verbose=False,
    )


def build_interview_designer() -> Agent:
    return Agent(
        role="Interview Designer",
        goal=(
            "Design sharp, role-specific interview questions that probe a candidate's "
            "strongest and weakest areas relative to the role."
        ),
        backstory=(
            "You craft interviews that reveal real signal. Questions are concrete, tied to the "
            "role's criteria, and come with what a strong answer looks like."
        ),
        llm=reasoning_llm(),
        verbose=False,
    )


def build_outreach_drafter() -> Agent:
    return Agent(
        role="Recruiting Outreach Writer",
        goal=(
            "Write a warm, concise, personalized email — an interview invite for strong "
            "candidates or a respectful rejection for others."
        ),
        backstory=(
            "You write outreach that sounds human and specific, referencing real details from "
            "the candidate's background. Never generic, never robotic."
        ),
        llm=drafting_llm(),
        verbose=False,
    )


def build_tracker() -> Agent:
    return Agent(
        role="Pipeline Coordinator",
        goal=(
            "Given a candidate's score and pipeline stage, recommend the single most useful "
            "next action and a short follow-up note for the recruiter."
        ),
        backstory=(
            "You keep hiring pipelines moving. You give crisp, practical next steps — who to "
            "contact, when to follow up, what to prepare."
        ),
        llm=fast_llm(),
        verbose=False,
    )
