from __future__ import annotations

from agents import Agent, Runner, SQLiteSession, function_tool

from src.config import SESSION_DB_PATH, get_settings
from src.instructions import get_instruction
from src.rag import SimpleRAG
from src.schemas import FinalLabResponse, KnowledgeSummary, RequirementSummary


class AgenticLabSystem:
    def __init__(self) -> None:
        settings = get_settings()
        self.rag = SimpleRAG()
        self.session = SQLiteSession("agentic_lab", str(SESSION_DB_PATH))

        @function_tool
        def retrieve_course_knowledge(query: str, top_k: int = 2) -> str:
            """Retrieve grounded course knowledge from the local 20-document RAG collection."""
            return self.rag.search_as_text(query=query, top_k=top_k)

        self.requirements_agent = Agent(
            name="Requirements Analyst",
            model=settings.agent_model,
            instructions=get_instruction("requirements_agent"),
            output_type=RequirementSummary,
        )
        self.knowledge_agent = Agent(
            name="Knowledge Researcher",
            model=settings.agent_model,
            instructions=get_instruction("knowledge_agent"),
            tools=[retrieve_course_knowledge],
            output_type=KnowledgeSummary,
        )
        self.response_agent = Agent(
            name="Response Composer",
            model=settings.agent_model,
            instructions=get_instruction("response_agent"),
        )
        self.orchestrator = Agent(
            name="Lab Orchestrator",
            model=settings.agent_model,
            instructions=get_instruction("orchestrator"),
            tools=[
                self.requirements_agent.as_tool(
                    tool_name="analyze_requirements",
                    tool_description="Extract the goal, constraints, and missing details from the user request.",
                ),
                self.knowledge_agent.as_tool(
                    tool_name="research_with_rag",
                    tool_description="Use retrieval-augmented generation over the local course documents.",
                ),
                self.response_agent.as_tool(
                    tool_name="compose_response",
                    tool_description="Turn the specialist outputs into a concise final answer.",
                ),
            ],
            output_type=FinalLabResponse,
        )

    def ask(self, user_message: str) -> FinalLabResponse:
        result = Runner.run_sync(self.orchestrator, user_message, session=self.session)
        return result.final_output


def run_agentic_lab() -> None:
    system = AgenticLabSystem()
    print("Running agentic lab. Type 'exit' to stop.")
    while True:
        user_input = input("You: ").strip()
        if user_input.lower() == "exit":
            break
        response = system.ask(user_input)
        print(f"Summary: {response.summary}")
        print(f"Recommended actions: {response.recommended_actions}")
        print(f"Evidence sources: {response.evidence_sources}")
        print(f"Delegated agents: {response.delegated_agents}")


if __name__ == "__main__":
    run_agentic_lab()
