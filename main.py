#!/usr/bin/env python3
"""Multilingual RAG demo — FastAPI backend with SSE streaming."""

import json
import os
from collections.abc import Iterator
from contextlib import asynccontextmanager

import cohere
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse

DOCUMENTS = [
    # English
    {"id": "en-1", "lang": "EN", "text": "Our Kubernetes clusters auto-scale based on CPU and memory thresholds, ensuring zero-downtime deployments across all production environments."},
    {"id": "en-2", "lang": "EN", "text": "The data pipeline ingests 50 million events per day using Apache Kafka, with exactly-once delivery semantics guaranteed by transactional producers."},
    {"id": "en-3", "lang": "EN", "text": "Role-based access control is enforced at the API gateway layer, where JWT tokens are validated and scopes are checked before routing to backend services."},
    {"id": "en-4", "lang": "EN", "text": "Our SLA guarantees 99.95% uptime. Incidents are triaged by on-call engineers using PagerDuty, and postmortems are published within 48 hours."},
    {"id": "en-5", "lang": "EN", "text": "Model training runs on a GPU cluster managed by SLURM. Experiment tracking is handled by MLflow, with artifacts stored in S3-compatible object storage."},
    # Spanish
    {"id": "es-1", "lang": "ES", "text": "El sistema de autenticación utiliza OAuth 2.0 con flujo PKCE para aplicaciones móviles, garantizando que los tokens de acceso expiren en 15 minutos por razones de seguridad."},
    {"id": "es-2", "lang": "ES", "text": "Las bases de datos de producción se replican en tres zonas de disponibilidad. Las copias de seguridad incrementales se ejecutan cada hora y las completas cada noche."},
    {"id": "es-3", "lang": "ES", "text": "El equipo de plataforma despliega microservicios mediante pipelines CI/CD en GitLab. Cada merge request requiere aprobación de al menos dos ingenieros senior."},
    {"id": "es-4", "lang": "ES", "text": "La monitorización de la infraestructura se realiza con Prometheus y Grafana. Las alertas se configuran con umbrales de latencia p99 superiores a 200 milisegundos."},
    {"id": "es-5", "lang": "ES", "text": "Los logs de aplicación se centralizan en Elasticsearch usando el stack ELK. La retención de logs es de 90 días para cumplir con los requisitos de auditoría."},
    # Japanese
    {"id": "ja-1", "lang": "JA", "text": "ゼロトラストアーキテクチャを採用しており、すべての内部APIコールはmTLS証明書による相互認証を必要とします。ネットワーク境界だけに頼らないセキュリティを実現しています。"},
    {"id": "ja-2", "lang": "JA", "text": "インシデント発生時はオンコールエンジニアがPagerDutyで通知を受け、30分以内に初期対応を開始します。重大障害はP0として分類され、CEOへの報告が義務付けられています。"},
    {"id": "ja-3", "lang": "JA", "text": "機械学習モデルのサービングにはTorchServeを使用しており、A/Bテストはフィーチャーフラグで制御されます。モデルのレイテンシP95目標は100ミリ秒以下です。"},
    {"id": "ja-4", "lang": "JA", "text": "データウェアハウスはSnowflakeで構築されており、dbtを使ってデータ変換パイプラインを管理しています。毎朝6時にスケジュールされたジョブが最新のビジネスレポートを生成します。"},
    {"id": "ja-5", "lang": "JA", "text": "コンテナイメージはECRで管理されており、Trivyによる脆弱性スキャンがCI/CDパイプラインに組み込まれています。Critical以上の脆弱性が検出された場合はデプロイが自動でブロックされます。"},
]

co: cohere.ClientV2 | None = None
doc_embeddings: np.ndarray | None = None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = b / np.linalg.norm(b)
    return a_norm @ b_norm


@asynccontextmanager
async def lifespan(app: FastAPI):
    global co, doc_embeddings
    api_key = os.environ.get("COHERE_API_KEY")
    if not api_key:
        raise RuntimeError("COHERE_API_KEY environment variable not set.")
    co = cohere.ClientV2(api_key)
    print("Embedding documents on startup...")
    resp = co.embed(
        texts=[d["text"] for d in DOCUMENTS],
        model="embed-v4.0",
        input_type="search_document",
        embedding_types=["float"],
    )
    doc_embeddings = np.array(resp.embeddings.float)
    print(f"Ready — {len(DOCUMENTS)} documents embedded.")
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse("index.html")


def sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


def stream_query(query: str) -> Iterator[str]:
    try:
        # Step 1 — embed query + retrieve
        q_resp = co.embed(texts=[query], model="embed-v4.0", input_type="search_query", embedding_types=["float"])
        q_emb = np.array(q_resp.embeddings.float[0])
        scores = cosine_similarity(doc_embeddings, q_emb)
        top5_idx = np.argsort(scores)[::-1][:5]
        candidates = [
            {**DOCUMENTS[i], "score": round(float(scores[i]), 4)}
            for i in top5_idx
        ]
        yield sse({"type": "retrieve", "docs": candidates})

        # Step 2 — rerank
        rerank_resp = co.rerank(
            query=query,
            documents=[d["text"] for d in candidates],
            model="rerank-v4.0-pro",
            top_n=3,
        )
        reranked = [
            {**candidates[r.index], "relevance": round(r.relevance_score, 4)}
            for r in rerank_resp.results
        ]
        yield sse({"type": "rerank", "docs": reranked})

        # Step 3 — stream generate
        context = "\n\n".join(
            f"[Source {i+1} — {d['lang']}]: {d['text']}"
            for i, d in enumerate(reranked)
        )
        system_prompt = (
            "You are a helpful enterprise technical assistant. "
            "Answer using only the provided context. "
            "Always respond in English, regardless of what language the context documents are written in.\n\n"
            f"Context:\n{context}"
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]
        for event in co.chat_stream(model="command-a-plus-05-2026", messages=messages):
            if event.type == "content-delta":
                text = event.delta.message.content.text
                if text:
                    yield sse({"type": "token", "text": text})

        yield sse({"type": "done"})

    except Exception as e:
        yield sse({"type": "error", "message": str(e)})


@app.get("/api/query")
def query(q: str):
    if not q.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    return StreamingResponse(stream_query(q), media_type="text/event-stream")
