import logging
from collections import OrderedDict

from tools.document.token_estimate import estimate_tokens

logger = logging.getLogger("tools.document.metadata")

_MAX_SECTIONS_SHOWN = 20
_METADATA_BRIEF_CACHE: OrderedDict[tuple, str] = OrderedDict()
_METADATA_BRIEF_CACHE_MAX = 256


def build_document_metadata_brief(catalog, vector_store, file_ids: list) -> str:
    if not file_ids:
        return ""

    blocks = []
    for file_id in file_ids:
        entry = catalog.entries.get(file_id) if catalog is not None else None
        cache_key = (
            id(vector_store),
            file_id,
            str(getattr(entry, "uploaded_at", "")),
            getattr(entry, "size_bytes", None),
        )
        cached_block = _METADATA_BRIEF_CACHE.get(cache_key)
        if cached_block is not None:
            _METADATA_BRIEF_CACHE.move_to_end(cache_key)
            blocks.append(cached_block)
            continue

        vector_error = False
        try:
            chunks = vector_store.get_by_filter({"file_id": file_id})
        except Exception as exc:
            logger.warning("build_document_metadata_brief: failed to read chunks for %s: %s", file_id, exc)
            chunks = []
            vector_error = True
        table_chunks = [c for c in chunks if c.metadata.get("type") == "table"]
        prose_chunks = [c for c in chunks if c.metadata.get("type") != "table"]

        sections = []
        seen = set()
        for c in prose_chunks:
            title = c.metadata.get("section", "")
            if title and title not in seen:
                seen.add(title)
                sections.append(title)

        estimated_tokens = sum(estimate_tokens(c.text) for c in chunks)

        lines = [f"- file_id: {file_id}"]
        if entry is not None:
            lines.append(f"  filename: {entry.filename}")
            lines.append(f"  file_type: {entry.file_type}")
            if entry.page_count is not None:
                lines.append(f"  page_count: {entry.page_count}")
        if vector_error:
            lines.append("  vector_store_status: temporarily unavailable (chunk details could not be loaded)")
        else:
            lines.append(f"  chunk_count: {len(chunks)}")
            lines.append(f"  estimated_token_count: ~{estimated_tokens}")
            lines.append(f"  table_count: {len(table_chunks)}")
            if sections:
                shown = sections[:_MAX_SECTIONS_SHOWN]
                more = f" (+{len(sections) - _MAX_SECTIONS_SHOWN} more)" if len(sections) > _MAX_SECTIONS_SHOWN else ""
                lines.append(f"  section_headings: {', '.join(shown)}{more}")
            else:
                lines.append("  section_headings: none detected")

        block = "\n".join(lines)
        if not vector_error:
            _METADATA_BRIEF_CACHE[cache_key] = block
            if len(_METADATA_BRIEF_CACHE) > _METADATA_BRIEF_CACHE_MAX:
                _METADATA_BRIEF_CACHE.popitem(last=False)
        blocks.append(block)

    return "\n".join(blocks)
