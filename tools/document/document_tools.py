import logging
import time

from llm_provider import LLMProvider
from tools.ask_user import AskUserMixin
from tools.coercion import (
    CoercedFileIdList,
    ExactChunkId,
    ExactFileId,
    ExactTableRef,
    OptionalCoercedFileIdList,
)
from vectordb.base import VectorStoreError
from tools.document.models import (
    ChunkResult,
    ComparisonResult,
    FileOverview,
    SectionInfo,
    TableInfo,
    VerificationResult,
)
from tools.llm_call import ask_llm

try:
    from monitoring.wrappers.tools import trace_tool
except Exception:
    def trace_tool(*args, **kwargs):
        return lambda fn: fn

logger = logging.getLogger("tools.document")

VERIFY_PROMPT = """Chunk text:
{text}

Claim: {claim}

Does the chunk text support the claim? Answer with SUPPORTED or NOT_SUPPORTED, then a pipe |, then a one sentence reason.
"""

EXPAND_QUERY_PROMPT = """A user asked this question about a document:
{objective}

Write 3 alternate ways to phrase a search query for finding relevant passages - using
different wording, synonyms, or related terms than the original, since relevant text doesn't
always use the same words as the question. Reply with exactly 3 lines, one reformulation per
line, nothing else.
"""


_KEEP_CHUNK_META_KEYS = ("page", "section", "chunk_index", "table_ref")


class DocumentTools(AskUserMixin):
    def __init__(self, assigned_files: list, vector_store, reranker=None, llm_provider=None, file_service=None):
        self.assigned_file_ids = [f.file_id for f in assigned_files]
        self.ask_user_source = "document_agent"
        self.vector_store = vector_store
        self.reranker = reranker
        self.llm_provider = llm_provider or LLMProvider()
        self.file_service = file_service
        self._chunk_cache: dict[str, ChunkResult] = {}
        self._seen_chunk_ids: set[str] = set()
        self.used_file_ids: list[str] = []

    def reset_run_cache(self) -> None:
        self._chunk_cache.clear()
        self._seen_chunk_ids.clear()
        self.used_file_ids = []

    def _record_used_file(self, file_id: str) -> None:
        if file_id and file_id in self.assigned_file_ids and file_id not in self.used_file_ids:
            self.used_file_ids.append(file_id)

    def _check_assigned(self, file_id: str) -> str:
        clean_id = (file_id or "").strip()
        if not clean_id or clean_id not in self.assigned_file_ids:
            raise ValueError(
                f"file_id '{file_id}' is not assigned to this agent. "
                f"Use an exact file_id from: {self.assigned_file_ids}"
            )
        return clean_id

    def _scoped_file_ids(self, file_ids: list = None) -> list:
        if not file_ids:
            return self.assigned_file_ids
        return [self._check_assigned(fid) for fid in file_ids]

    def _to_result(self, chunk) -> ChunkResult:
        raw_meta = dict(chunk.metadata or {})
        score = raw_meta.pop("score", 0.0)
        slim_meta = {k: raw_meta[k] for k in _KEEP_CHUNK_META_KEYS if k in raw_meta and raw_meta[k] is not None}
        return ChunkResult(chunk_id=chunk.chunk_id, file_id=chunk.file_id, text=chunk.text, score=score, metadata=slim_meta)

    def _vector_call(self, op_name: str, fn):
        try:
            return fn()
        except VectorStoreError as exc:
            logger.warning("document_tools.%s vector store failure: %s", op_name, exc)
            raise VectorStoreError(
                "Document search storage is temporarily unavailable. Do not retry repeatedly; "
                "inform the user that document search could not be reached right now."
            ) from exc
        except Exception as exc:
            logger.exception("document_tools.%s unexpected vector store failure", op_name)
            raise VectorStoreError(
                "Document search failed unexpectedly. Inform the user that the document could not be searched right now."
            ) from exc

    def _to_table_info(self, chunk) -> TableInfo:
        meta = chunk.metadata
        columns = [c.strip() for c in meta.get("columns", "").split(",") if c.strip()]
        caption = chunk.text.split("\nColumns:")[0].strip()
        return TableInfo(
            table_ref=meta.get("table_ref", ""),
            page=meta.get("page", 0),
            caption=caption,
            columns=columns,
            row_count=meta.get("row_count", 0),
        )

    def get_file_overview(self, file_id: ExactFileId) -> FileOverview:
        """Sections, tables, and a quick list of key topics (from section headings) for one
        file_id. Your task message already includes this level of detail for every assigned file
        (see the "Document metadata" block) - don't call this again just to re-derive it. Only
        reach for this mid-investigation if you need a fresher/deeper look at one specific file_id
        than the initial brief gave you."""
        file_id = self._check_assigned(file_id)
        self._record_used_file(file_id)
        sections = self.list_file_sections(file_id)
        tables = self.list_tables(file_id)
        key_topics = [s.section_title for s in sections if s.section_title][:10]
        return FileOverview(file_id=file_id, sections=sections, tables=tables, key_topics=key_topics)

    def expand_query(self, objective: str) -> list:
        """Generate 3 alternate phrasings of the objective, to widen semantic search recall
        beyond its literal wording. Call this when an initial search_documents call comes up
        thin or off-target, then re-search using the original objective plus a couple of these
        reformulations - relevant text doesn't always match the question's exact words."""
        client = self.llm_provider.get_client()
        response = ask_llm(client, EXPAND_QUERY_PROMPT.format(objective=objective))
        return [line.strip("- ").strip() for line in response.strip().splitlines() if line.strip()]

    @trace_tool(name="search_documents", component="tool.document.search", step_type="retriever")
    def search_documents(self, query: str, file_ids: OptionalCoercedFileIdList = None, top_k: int = 5) -> list:
        """Semantic search across assigned files (or a subset via exact file_ids) for chunks
        relevant to query. Call this first for most objectives - returns up to top_k ChunkResults."""
        scoped = self._scoped_file_ids(file_ids)
        filters = {"file_id": {"$in": scoped}}
        fetch_k = top_k * 2 if self.reranker else top_k

        query_start = time.perf_counter()
        chunks = self._vector_call(
            "search_documents",
            lambda: self.vector_store.query(query, fetch_k, filters=filters),
        )
        query_s = time.perf_counter() - query_start

        rerank_s = 0.0
        if self.reranker:
            rerank_start = time.perf_counter()
            try:
                chunks = self.reranker.rank(query, chunks, top_k=top_k)
            except Exception:
                logger.warning(
                    "reranker failed, falling back to unreranked vector_store results "
                    "(query=%r, %d chunks)", query, len(chunks), exc_info=True,
                )
                chunks = chunks[:top_k]
            rerank_s = time.perf_counter() - rerank_start

        logger.info(
            "search_documents took %.3fs (vector_query=%.3fs, rerank=%.3fs, fetch_k=%d, top_k=%d)",
            query_s + rerank_s, query_s, rerank_s, fetch_k, top_k,
        )
        out = []
        for c in chunks[:top_k]:
            res = self._to_result(c)
            self._record_used_file(res.file_id)
            self._chunk_cache[res.chunk_id] = res
            if res.chunk_id in self._seen_chunk_ids:
                out.append(ChunkResult(
                    chunk_id=res.chunk_id,
                    file_id=res.file_id,
                    text="[Already retrieved earlier in this run - reuse the earlier chunk text]",
                    score=res.score,
                    metadata=res.metadata,
                ))
            else:
                self._seen_chunk_ids.add(res.chunk_id)
                out.append(res)
        return out

    def search_within_file(self, file_id: ExactFileId, query: str, top_k: int = 5) -> list:
        """Semantic search restricted to one exact file_id. Use this instead of search_documents
        when the objective already tells you which document to look in."""
        file_id = self._check_assigned(file_id)
        return self.search_documents(query, file_ids=[file_id], top_k=top_k)

    def get_chunk(self, chunk_id: ExactChunkId) -> ChunkResult:
        """Fetch one chunk by its exact chunk_id."""
        cached = self._chunk_cache.get(chunk_id)
        if cached is not None:
            self._record_used_file(cached.file_id)
            return cached
        results = self._vector_call("get_chunk", lambda: self.vector_store.get_by_id([chunk_id]))
        if not results:
            raise ValueError(f"chunk_id '{chunk_id}' not found")
        res = self._to_result(results[0])
        self._record_used_file(res.file_id)
        self._chunk_cache[chunk_id] = res
        return res

    def get_surrounding_chunks(self, chunk_id: ExactChunkId, window: int = 1) -> list:
        """Fetch the chunks immediately before/after a chunk_id (up to window chunks on each
        side, same file, ordered by position). Use this when a chunk's text seems cut off and
        you need more surrounding context to understand it fully."""
        target = self.get_chunk(chunk_id)
        chunk_index = target.metadata.get("chunk_index")
        if chunk_index is None:
            return [target]

        filters = {
            "$and": [
                {"file_id": target.file_id},
                {"chunk_index": {"$gte": chunk_index - window}},
                {"chunk_index": {"$lte": chunk_index + window}},
            ]
        }
        chunks = self._vector_call(
            "get_surrounding_chunks",
            lambda: self.vector_store.get_by_filter(filters),
        )
        chunks.sort(key=lambda c: c.metadata.get("chunk_index", 0))
        return [self._to_result(c) for c in chunks]

    def list_file_sections(self, file_id: ExactFileId) -> list:
        """List every section/heading in a file by its exact file_id with its page range. Use
        this to understand a long document's structure before deciding where to search."""
        file_id = self._check_assigned(file_id)
        self._record_used_file(file_id)
        chunks = self._vector_call(
            "list_file_sections",
            lambda: self.vector_store.get_by_filter({"file_id": file_id}),
        )

        sections = {}
        for chunk in chunks:
            title = chunk.metadata.get("section", "")
            if not title:
                continue
            page = chunk.metadata.get("page", 0)
            if title not in sections:
                sections[title] = [page, page]
            else:
                sections[title][0] = min(sections[title][0], page)
                sections[title][1] = max(sections[title][1], page)

        return [SectionInfo(section_title=t, page_start=b[0], page_end=b[1]) for t, b in sections.items()]

    @trace_tool(name="compare_documents", component="tool.document.compare", step_type="tool")
    def compare_documents(self, file_ids: CoercedFileIdList, query: str, top_k_per_file: int = 5) -> ComparisonResult:
        """Run the same query separately against each exact file_id and return per-file
        results. Use this when the objective asks you to compare, contrast, or find differences
        across multiple documents."""
        per_file = {}
        for file_id in file_ids:
            per_file[file_id] = self.search_within_file(file_id, query, top_k=top_k_per_file)
        return ComparisonResult(per_file_findings=per_file)

    def search_for_contradictions(self, claim: str, file_ids: OptionalCoercedFileIdList = None) -> list:
        """Search for chunks that might contradict or be inconsistent with a specific claim.
        Use this to stress-test a finding before reporting it as confident."""
        negated_query = f"evidence that contradicts or is inconsistent with: {claim}"
        return self.search_documents(negated_query, file_ids=file_ids)

    def list_tables(self, file_id: ExactFileId) -> list:
        """List every table extracted from an exact file_id - page, caption, columns, row_count,
        and table_ref (the id a Tabular Agent can query for the table's actual values). No search
        ranking involved, this returns every table for the file deterministically. Use this
        (or search_tables) instead of guessing via search_documents whenever the objective is
        about what tables exist in a document."""
        file_id = self._check_assigned(file_id)
        self._record_used_file(file_id)
        filters = {"$and": [{"file_id": file_id}, {"type": "table"}]}
        chunks = self._vector_call("list_tables", lambda: self.vector_store.get_by_filter(filters))
        return [self._to_table_info(c) for c in chunks]

    def search_tables(self, query: str, file_ids: OptionalCoercedFileIdList = None, top_k: int = 5) -> list:
        """Semantic search restricted to tables only (their captions and column names), so
        prose chunks don't crowd out table matches. Use this instead of search_documents when
        the objective is about finding a specific table by topic, e.g. "the table showing
        annual returns"."""
        scoped = self._scoped_file_ids(file_ids)
        filters = {"$and": [{"file_id": {"$in": scoped}}, {"type": "table"}]}
        chunks = self._vector_call("search_tables", lambda: self.vector_store.query(query, top_k, filters=filters))
        for c in chunks:
            self._record_used_file(getattr(c, "file_id", ""))
        return [self._to_table_info(c) for c in chunks]

    def get_table(self, table_ref: ExactTableRef) -> TableInfo:
        """Fetch one table's info (page, caption, columns, row_count) by its exact table_ref. This
        does NOT return the table's actual row data - that lives in a Parquet file. If the
        objective needs the real values or any computation over a table, report its table_ref
        so the Tabular Agent can be invoked on it - never fabricate or compute table values
        yourself."""
        chunks = self._vector_call("get_table", lambda: self.vector_store.get_by_filter({"table_ref": table_ref}))
        if not chunks:
            raise ValueError(f"table_ref '{table_ref}' not found")
        self._record_used_file(getattr(chunks[0], "file_id", ""))
        return self._to_table_info(chunks[0])

    @trace_tool(name="verify_chunk_supports_claim", component="tool.document.verify", step_type="tool")
    def verify_chunk_supports_claim(self, chunk_id: ExactChunkId, claim: str) -> VerificationResult:
        """Check whether a specific chunk's text actually supports a claim (returns
        supported: bool, reasoning: str). Use this as a final sanity check on a chunk you plan
        to cite, especially if you're not fully sure it says what you think it says."""
        chunk = self.get_chunk(chunk_id)
        prompt = VERIFY_PROMPT.format(text=chunk.text, claim=claim)

        client = self.llm_provider.get_client()
        response = ask_llm(client, prompt)

        supported = response.strip().upper().startswith("SUPPORTED")
        reasoning = response.split("|", 1)[1].strip() if "|" in response else response.strip()
        return VerificationResult(supported=supported, reasoning=reasoning)
