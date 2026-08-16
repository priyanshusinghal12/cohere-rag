#!/usr/bin/env python3
"""Multilingual RAG demo: embed → retrieve → rerank → generate using Cohere."""

import os
import sys
import numpy as np
import cohere

DOCUMENTS = [
    # English — enterprise/technical
    {"id": "en-1", "lang": "English", "text": "Our Kubernetes clusters auto-scale based on CPU and memory thresholds, ensuring zero-downtime deployments across all production environments."},
    {"id": "en-2", "lang": "English", "text": "The data pipeline ingests 50 million events per day using Apache Kafka, with exactly-once delivery semantics guaranteed by transactional producers."},
    {"id": "en-3", "lang": "English", "text": "Role-based access control is enforced at the API gateway layer, where JWT tokens are validated and scopes are checked before routing to backend services."},
    {"id": "en-4", "lang": "English", "text": "Our SLA guarantees 99.95% uptime. Incidents are triaged by on-call engineers using PagerDuty, and postmortems are published within 48 hours."},
    {"id": "en-5", "lang": "English", "text": "Model training runs on a GPU cluster managed by SLURM. Experiment tracking is handled by MLflow, with artifacts stored in S3-compatible object storage."},

    # Spanish — enterprise/technical
    {"id": "es-1", "lang": "Spanish", "text": "El sistema de autenticación utiliza OAuth 2.0 con flujo PKCE para aplicaciones móviles, garantizando que los tokens de acceso expiren en 15 minutos por razones de seguridad."},
    {"id": "es-2", "lang": "Spanish", "text": "Las bases de datos de producción se replican en tres zonas de disponibilidad. Las copias de seguridad incrementales se ejecutan cada hora y las completas cada noche."},
    {"id": "es-3", "lang": "Spanish", "text": "El equipo de plataforma despliega microservicios mediante pipelines CI/CD en GitLab. Cada merge request requiere aprobación de al menos dos ingenieros senior."},
    {"id": "es-4", "lang": "Spanish", "text": "La monitorización de la infraestructura se realiza con Prometheus y Grafana. Las alertas se configuran con umbrales de latencia p99 superiores a 200 milisegundos."},
    {"id": "es-5", "lang": "Spanish", "text": "Los logs de aplicación se centralizan en Elasticsearch usando el stack ELK. La retención de logs es de 90 días para cumplir con los requisitos de auditoría."},

    # Japanese — enterprise/technical
    {"id": "ja-1", "lang": "Japanese", "text": "ゼロトラストアーキテクチャを採用しており、すべての内部APIコールはmTLS証明書による相互認証を必要とします。ネットワーク境界だけに頼らないセキュリティを実現しています。"},
    {"id": "ja-2", "lang": "Japanese", "text": "インシデント発生時はオンコールエンジニアがPagerDutyで通知を受け、30分以内に初期対応を開始します。重大障害はP0として分類され、CEOへの報告が義務付けられています。"},
    {"id": "ja-3", "lang": "Japanese", "text": "機械学習モデルのサービングにはTorchServeを使用しており、A/Bテストはフィーチャーフラグで制御されます。モデルのレイテンシP95目標は100ミリ秒以下です。"},
    {"id": "ja-4", "lang": "Japanese", "text": "データウェアハウスはSnowflakeで構築されており、dbtを使ってデータ変換パイプラインを管理しています。毎朝6時にスケジュールされたジョブが最新のビジネスレポートを生成します。"},
    {"id": "ja-5", "lang": "Japanese", "text": "コンテナイメージはECRで管理されており、Trivyによる脆弱性スキャンがCI/CDパイプラインに組み込まれています。Critical以上の脆弱性が検出された場合はデプロイが自動でブロックされます。"},
]


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b)
    return a_norm @ b_norm


def embed(co: cohere.ClientV2, texts: list[str], input_type: str) -> np.ndarray:
    resp = co.embed(
        texts=texts,
        model="embed-v4.0",
        input_type=input_type,
        embedding_types=["float"],
    )
    return np.array(resp.embeddings.float)


def run(query: str) -> None:
    api_key = os.environ.get("COHERE_API_KEY")
    if not api_key:
        sys.exit("Error: COHERE_API_KEY environment variable not set.")

    co = cohere.ClientV2(api_key)

    print(f"\nQuery: {query}\n")
    print("Embedding documents...")
    doc_texts = [d["text"] for d in DOCUMENTS]
    doc_embeddings = embed(co, doc_texts, input_type="search_document")

    print("Embedding query and retrieving top 5...")
    query_embedding = embed(co, [query], input_type="search_query")[0]
    scores = cosine_similarity(doc_embeddings, query_embedding)
    top5_indices = np.argsort(scores)[::-1][:5]
    candidates = [DOCUMENTS[i] for i in top5_indices]

    print("Top 5 candidates by cosine similarity:")
    for i, doc in enumerate(candidates):
        print(f"  [{i+1}] ({doc['lang']}, score={scores[top5_indices[i]]:.3f}) {doc['text'][:80]}...")

    print("\nReranking with rerank-v4.0-pro...")
    rerank_resp = co.rerank(
        query=query,
        documents=[d["text"] for d in candidates],
        model="rerank-v4.0-pro",
        top_n=3,
    )
    reranked = [(candidates[r.index], r.relevance_score) for r in rerank_resp.results]

    print("Top 3 after reranking:")
    for rank, (doc, score) in enumerate(reranked):
        print(f"  [{rank+1}] ({doc['lang']}, relevance={score:.3f}) {doc['text'][:80]}...")

    context = "\n\n".join(
        f"[Source {i+1} — {doc['lang']}]: {doc['text']}"
        for i, (doc, _) in enumerate(reranked)
    )
    system_prompt = (
        "You are a helpful enterprise technical assistant. "
        "Answer the user's question using only the provided context. "
        "If the context is in a different language than the question, still answer in English.\n\n"
        f"Context:\n{context}"
    )

    print("\nGenerating answer with Command A+...")
    chat_resp = co.chat(
        model="command-a-plus-05-2026",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ],
    )

    print("\n" + "=" * 60)
    print("ANSWER")
    print("=" * 60)
    answer = next(c.text for c in chat_resp.message.content if c.type == "text")
    print(answer)
    print("\nSources used:")
    for i, (doc, score) in enumerate(reranked):
        print(f"  [{i+1}] {doc['id']} ({doc['lang']}) — relevance {score:.3f}")
        print(f"       {doc['text'][:100]}...")
    print("=" * 60)


if __name__ == "__main__":
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else (
        "How does the system handle security incidents and what is the on-call process?"
    )
    run(query)
