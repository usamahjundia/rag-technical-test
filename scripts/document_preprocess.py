import re
from itertools import chain
from typing import NamedTuple

from unstructured.partition.auto import partition


class Section(NamedTuple):
    title: str
    content: str


def is_header(text: str) -> bool:
    pattern = r"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})\.[ \w]+"
    return re.match(pattern, text) is not None


def get_centroid(member):
    a, b = member.metadata.coordinates.points[0]
    c, d = member.metadata.coordinates.points[2]
    return (member.metadata.page_number, (b + d) / 2, (a + c) / 2)


def partition_document_into_sections(document_path: str) -> tuple[str, list[Section]]:
    doc = partition(docpath, strategy="fast")
    doc = sorted(doc, key=lambda m: get_centroid(m))

    title = None
    last_section = None
    content_accum = []
    sections: list[Section] = []
    for member in doc:
        text = member.text.strip()
        if title is None:
            title = text
            continue
        if is_header(text):
            if last_section is not None and content_accum:
                sections.append(
                    Section(title=last_section, content="\n".join(content_accum))
                )
                content_accum = list()
            elif last_section is not None and not content_accum:
                print(f"Warning: Found empty section between {last_section} and {text}")
            last_section = text
            continue
        if not text:
            continue
        content_accum.append(text)
    if content_accum:
        sections.append(Section(title=last_section, content="\n".join(content_accum)))
    return title, sections


def merge_chunks_with_separator(chunks: list[str], separator: str) -> str:
    return separator.join(chunks)


def merge_until_just_below_limit(chunks: list[str], separator: str, chunk_size: int):
    last_index = -1
    seplen = len(separator)
    accum = ""
    for i, chunk in enumerate(chunks):
        if (len(chunk) + len(accum) + seplen if i > 0 else 0) > chunk_size:
            break
        if i > 0:
            accum += separator
        accum += chunk
        last_index = i
    return accum, last_index


def join_chunks(splits: tuple[str, str]) -> str:
    final_text = ""
    for split in splits[::-1]:
        chunk, sep, _ = split
        if final_text:
            final_text = sep + final_text
        final_text = chunk + final_text
    return final_text


# TODO: FIX
def chunk_based_on_recursive_structure(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] = ["\n\n", "\n", " ", ""],
) -> list[str]:
    splits = text.split(separators[0])
    splits = [(s, "\n\n", 0) for s in splits]
    if len(separators) > 1:
        for sep_idx in range(len(separators) - 1):
            splits_copy = splits.copy()
            separator = separators[sep_idx + 1]
            for i, split in enumerate(splits):
                chunk, _, split_sep_idx = split
                if (len(chunk) > chunk_size) and split_sep_idx == sep_idx:
                    inner_split = chunk.split(separator)
                    inner_split = [(i, separator, sep_idx + 1) for i in inner_split]
                    splits_copy[i] = inner_split
            splits_copy = list(
                chain(*(i if isinstance(i, list) else (i,) for i in splits_copy))
            )
            splits = splits_copy.copy()
    text_chunks: list[str] = []
    accumulator = []
    total_length = 0
    for split in splits:
        chunk, sep, _ = split
        chunklen = len(chunk)
        seplen = len(sep)
        if (total_length + chunklen + seplen) > chunk_size:
            if accumulator:
                merged_chunk = join_chunks(accumulator)
                text_chunks.append(merged_chunk)
            for i in range(len(accumulator)):
                if not accumulator:
                    break
                tl_le_overlap = total_length <= chunk_overlap
                tl_appended_le_chunksize = (
                    total_length + chunklen + seplen if accumulator else 0
                ) <= chunk_size
                tl_lz = total_length == 0
                if tl_appended_le_chunksize and (tl_le_overlap or tl_lz):
                    break
                popped_split = accumulator[0]
                popped_chunk, popped_sep, _ = popped_split
                accumulator = accumulator[1:]
                total_length -= len(popped_chunk) + (
                    len(popped_sep) if accumulator else 0
                )
        accumulator.append(split)
        total_length += chunklen + (seplen if accumulator else 0)
    if accumulator:
        merged_chunk = join_chunks(accumulator)
        text_chunks.append(merged_chunk)
    return text_chunks


def semantic_chunking(
    document_title: str,
    document_sections: list[Section],
    max_chunk_size: int = 500,
    overlap: int = 50,
) -> list[str]:
    chunks: list[str] = []
    for section in document_sections:
        section_chunks = []
        section_context = f"Teks ini berasal dari dokumen dengan judul {document_title} pada bab {section.title}."
        semantic_context_length = len(section_context) + 1
        if len(section.content) > max_chunk_size:
            section_chunks.extend(
                chunk_based_on_recursive_structure(
                    section.content, max_chunk_size - semantic_context_length, overlap
                )
            )
        else:
            section_chunks.append(section.content)
        section_chunks = [section_context + "\n" + chunk for chunk in section_chunks]
        chunks.extend(section_chunks)
    return chunks


def process_document(
    document_path: str, chunk_size: int = 500, overlap: int = 50
) -> list[str]:
    document_title, document_sections = partition_document_into_sections(document_path)
    return semantic_chunking(document_title, document_sections, chunk_size, overlap)


if __name__ == "__main__":
    import sys
    from uuid import uuid4

    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, PointStruct, VectorParams
    sys.path.append("E:/Work/Apply/LIPPO/technical_test/simple-rag-technical-test/")
    from rag_demo import vector

    docpath = "docs/rules_doc.pdf"
    embedding_model_endpoint = "http://127.0.0.1:8081/v1/embeddings"
    qdrantdb_url = "http://localhost:6333"

    qdrantclient = QdrantClient(url=qdrantdb_url)
    if not qdrantclient.collection_exists("rule_rag"):
        qdrantclient.create_collection(
            collection_name="rule_rag",
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )

    chunks = process_document(docpath)
    vector_embeddings = vector.call_embedding_api(chunks, url=embedding_model_endpoint)
    points = [
        PointStruct(
            id=uuid4().hex,
            vector=embedding.astype(float).tolist()[:1024],
            payload={"text": chunk},
        )
        for chunk, embedding in zip(chunks, vector_embeddings)
    ]
    qdrantclient.upsert(
        "rule_rag",
        wait=True,
        points=points
    )
