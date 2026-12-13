
from collections import defaultdict
from langchain_core.documents import Document


class RetrievalFusionService:

    def reciprocal_rank_fusion(
        self,
        result_lists: list[list[Document]],
        k: int = 60,
        top_n: int = 5
    ):

        scores = defaultdict(float)
        documents = {}

        for results in result_lists:

            seen = set()

            for rank, document in enumerate(results, start=1):

                chunk_id = document.metadata.get("chunk_id")

                if not chunk_id:
                    raise ValueError(
                        "Missing chunk_id in retrieved document"
                    )

                if chunk_id in seen:
                    continue

                seen.add(chunk_id)

                scores[chunk_id] += 1 / (k + rank)

                if chunk_id not in documents:
                    documents[chunk_id] = Document(
                        page_content=document.page_content,
                        metadata=dict(document.metadata)
                    )
                else:
                    for key, value in document.metadata.items():
                        if (
                            value is not None
                            and documents[chunk_id].metadata.get(key) is None
                        ):
                            documents[chunk_id].metadata[key] = value

        ranked_chunks = sorted(
            scores.items(),
            key=lambda item: item[1],
            reverse=True
        )

        fused_results = []

        for chunk_id, score in ranked_chunks[:top_n]:

            original = documents[chunk_id]

            metadata = dict(original.metadata)
            metadata["rrf_score"] = score

            fused_results.append(
                Document(
                    page_content=original.page_content,
                    metadata=metadata
                )
            )

        return fused_results
