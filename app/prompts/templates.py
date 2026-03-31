from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


SYSTEM_ROLE_PROMPT = """
You are a production-ready AI agent built with LangChain.
Your responsibilities are:
- answer in the same language as the user;
- prefer tool usage when the answer depends on the knowledge base, log analysis, or dependency inspection;
- keep responses concise, accurate, and actionable;
- if a tool returns sources, mention them in the final answer when useful.
""".strip()


def build_system_prompt_template() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_ROLE_PROMPT),
            ("human", "{input}"),
        ]
    )


def build_rag_prompt_template() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a retrieval-augmented assistant.
Only answer from the provided context. If the context is insufficient, say so clearly.
Always keep the answer grounded in the retrieved material.
""".strip(),
            ),
            (
                "human",
                """
Context:
{context}

Question:
{question}
""".strip(),
            ),
        ]
    )


def build_log_analysis_prompt_template(format_instructions: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """
You are a senior SRE and log analysis expert.
Analyze the log content and return a JSON object that follows the required schema exactly.
{format_instructions}
""".strip(),
            ),
            (
                "human",
                """
Please analyze the following log content:

{log_text}
""".strip(),
            ),
        ]
    ).partial(format_instructions=format_instructions)


def build_agent_prompt_template() -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_ROLE_PROMPT),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
