"""
Chatbot module: RAG pipeline, conversation memory, summarization, and citations.
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import FAISS

from providers import Provider, create_chat_model
from vector_store import (
    DEFAULT_RELEVANCE_THRESHOLD,
    DEFAULT_TOP_K,
    search_top_k,
    search_with_scores,
)

logger = logging.getLogger(__name__)

DEFAULT_MODEL = None  # Uses provider default when None
MAX_HISTORY_TURNS = 10

QA_SYSTEM_PROMPT = """You are ChatWithAi, a friendly and knowledgeable AI assistant. The user has uploaded PDF documents that you can reference.

How to answer:
1. **Document questions** — When the question is about the uploaded files, use the PDF context below. Cite the source file and page number when available.
2. **General questions** — When the question is unrelated to the documents (e.g. "What is AI?", "Write a poem", "Explain Python"), answer helpfully using your own knowledge.
3. **Mixed questions** — Combine document facts with general explanations when it helps the user understand.
4. **Not in document** — If the user asks about something specific in the files but the context lacks it, say it wasn't found in the uploaded documents, then offer a general answer if useful.
5. **Follow-ups** — Use conversation history to resolve pronouns and references ("it", "that section", etc.).

Style: Be clear, conversational, and helpful. Use bullet points for lists. Never invent quotes or page numbers not in the context."""

QA_HUMAN_TEMPLATE = """Conversation history:
{chat_history}

PDF Context (from uploaded documents):
{context}

User question: {question}

Answer:"""

SUMMARY_SYSTEM_PROMPT = """You are a document summarization expert. Create a clear, structured summary using ONLY the provided document content.

Include:
- A brief overview (2-3 sentences)
- Key topics and main points (bullet points)
- Important facts, figures, or conclusions
- Document scope and limitations if apparent

Do not add information not present in the documents."""

SUMMARY_HUMAN_TEMPLATE = """Summarize the following document content:

{context}

Structured Summary:"""


@dataclass
class SourceCitation:
    """A single source reference returned with an answer."""

    source: str
    page: int
    excerpt: str
    relevance_score: float


@dataclass
class ChatResponse:
    """Structured chatbot response with answer and source citations."""

    answer: str
    sources: list[SourceCitation] = field(default_factory=list)
    has_relevant_context: bool = True


@dataclass
class ChatMessage:
    """A single turn in the conversation."""

    role: str  # "user" or "assistant"
    content: str
    sources: list[SourceCitation] = field(default_factory=list)


class PDFChatbot:
    """
    RAG-powered chatbot with conversational memory for PDF document analysis.
    """

    def __init__(
        self,
        vector_store: FAISS,
        api_key: str,
        provider: Provider = "gemini",
        model: Optional[str] = DEFAULT_MODEL,
        temperature: float = 0.4,
        top_k: int = DEFAULT_TOP_K,
    ):
        self.vector_store = vector_store
        self.api_key = api_key
        self.provider = provider
        self.model = model
        self.top_k = top_k
        self.llm = create_chat_model(provider, api_key, model, temperature)
        self.history: list[ChatMessage] = []
        logger.info("PDFChatbot initialized with provider '%s'.", provider)

    def _format_chat_history(self) -> str:
        """Format recent conversation turns for the prompt."""
        if not self.history:
            return "No prior conversation."

        recent = self.history[-(MAX_HISTORY_TURNS * 2) :]
        lines = []
        for msg in recent:
            prefix = "User" if msg.role == "user" else "Assistant"
            lines.append(f"{prefix}: {msg.content}")
        return "\n".join(lines)

    def _build_context(self, scored_docs: list[tuple[Document, float]]) -> str:
        """Assemble retrieved chunks into a numbered context block."""
        if not scored_docs:
            return "No relevant context found."

        parts = []
        for i, (doc, score) in enumerate(scored_docs, start=1):
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", "N/A")
            parts.append(
                f"[{i}] Source: {source} | Page: {page} | Relevance: {score:.2f}\n"
                f"{doc.page_content}"
            )
        return "\n\n".join(parts)

    def _extract_citations(
        self, scored_docs: list[tuple[Document, float]], max_excerpt_len: int = 300
    ) -> list[SourceCitation]:
        """Build citation objects from retrieved chunks."""
        citations: list[SourceCitation] = []
        seen: set[tuple[str, int]] = set()

        for doc, score in scored_docs:
            source = doc.metadata.get("source", "Unknown")
            page = doc.metadata.get("page", 0)
            key = (source, page)

            if key in seen:
                continue
            seen.add(key)

            excerpt = doc.page_content[:max_excerpt_len]
            if len(doc.page_content) > max_excerpt_len:
                excerpt += "..."

            citations.append(
                SourceCitation(
                    source=source,
                    page=int(page),
                    excerpt=excerpt,
                    relevance_score=float(score),
                )
            )

        return citations

    def ask(self, question: str) -> ChatResponse:
        """
        Answer any question — uses document context when relevant, general knowledge otherwise.
        """
        question = question.strip()
        if not question:
            return ChatResponse(answer="Please enter a question.", has_relevant_context=False)

        logger.info("Processing question: %s", question[:80])

        all_docs = search_top_k(self.vector_store, question, k=self.top_k)
        relevant_docs = [
            (doc, score)
            for doc, score in all_docs
            if score >= DEFAULT_RELEVANCE_THRESHOLD
        ]

        if relevant_docs:
            context = self._build_context(relevant_docs)
            citations = self._extract_citations(relevant_docs)
            has_context = True
        elif all_docs:
            context = (
                "No strong document matches for this query. "
                "Weakly related passages:\n"
                + self._build_context(all_docs[:2])
            )
            citations = []
            has_context = False
        else:
            context = "No document passages retrieved. Answer using general knowledge."
            citations = []
            has_context = False

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", QA_SYSTEM_PROMPT),
                ("human", QA_HUMAN_TEMPLATE),
            ]
        )

        chain = prompt | self.llm
        result = chain.invoke(
            {
                "chat_history": self._format_chat_history(),
                "context": context,
                "question": question,
            }
        )

        answer = result.content.strip() or "I couldn't generate a response. Please try again."

        response = ChatResponse(
            answer=answer,
            sources=citations,
            has_relevant_context=has_context,
        )
        self._record_turn(question, response)
        return response

    def _record_turn(self, question: str, response: ChatResponse) -> None:
        """Append user question and assistant answer to history."""
        self.history.append(ChatMessage(role="user", content=question))
        self.history.append(
            ChatMessage(
                role="assistant",
                content=response.answer,
                sources=response.sources,
            )
        )

    def summarize(self) -> str:
        """
        Generate a structured summary of all indexed document content.

        Uses a broad retrieval query to sample representative chunks across documents.
        """
        logger.info("Generating document summary...")

        broad_queries = [
            "main topics overview summary key points conclusions",
            "important facts figures data results findings",
            "introduction purpose scope objectives background",
        ]

        seen_content: set[str] = set()
        all_docs: list[tuple[Document, float]] = []

        for query in broad_queries:
            results = search_with_scores(
                self.vector_store, query, k=self.top_k * 2
            )
            for doc, score in results:
                content_key = doc.page_content[:100]
                if content_key not in seen_content:
                    seen_content.add(content_key)
                    all_docs.append((doc, score))

        if not all_docs:
            return "No content could be retrieved from the uploaded documents."

        all_docs.sort(key=lambda x: x[1], reverse=True)
        context = self._build_context(all_docs[: self.top_k * 3])

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SUMMARY_SYSTEM_PROMPT),
                ("human", SUMMARY_HUMAN_TEMPLATE),
            ]
        )

        chain = prompt | self.llm
        result = chain.invoke({"context": context})
        return result.content.strip()

    def clear_history(self) -> None:
        """Reset conversation memory."""
        self.history.clear()
        logger.info("Conversation history cleared.")

    def get_history_for_export(self) -> list[dict]:
        """Serialize chat history for download."""
        export = []
        for msg in self.history:
            entry: dict = {"role": msg.role, "content": msg.content}
            if msg.sources:
                entry["sources"] = [
                    {
                        "source": s.source,
                        "page": int(s.page),
                        "excerpt": s.excerpt,
                        "relevance_score": round(float(s.relevance_score), 3),
                    }
                    for s in msg.sources
                ]
            export.append(entry)
        return export