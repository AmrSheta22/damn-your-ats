"""Curated tech skill taxonomy, acronym/synonym pairs, implied skills, and MENA ATS rubric."""

from __future__ import annotations

import re

# ~260 core software, cloud, data, ML, security, testing, and architecture terms
TECH_SKILLS_CATALOG: tuple[str, ...] = (
    # Languages
    "python", "java", "javascript", "typescript", "go", "golang", "rust", "c#", "c++",
    "sql", "bash", "shell scripting", "kotlin", "swift", "php", "ruby", "scala",
    # Backend & APIs
    "fastapi", "django", "flask", "spring boot", "node.js", "express", "nestjs", ".net",
    "rest", "restful apis", "graphql", "grpc", "webhooks", "openapi", "swagger",
    "microservices", "distributed systems", "event-driven architecture", "serverless",
    "websockets", "api gateway", "idempotency", "rate limiting", "pagination",
    "asynchronous programming", "asyncio", "celery", "sqlalchemy", "alembic", "pydantic",
    # Frontend & Full-Stack SaaS
    "react", "next.js", "vue.js", "angular", "html5", "css3", "tailwind css", "redux",
    "vite", "webpack", "accessibility", "wcag", "responsive design", "prisma",
    "jest", "playwright", "cypress", "storybook", "core web vitals", "ssr",
    "design systems", "state management", "monorepo", "graphql federation",
    # Databases & Caching
    "postgresql", "postgres", "mysql", "mongodb", "redis", "elasticsearch", "opensearch",
    "dynamodb", "cassandra", "sqlite", "oracle", "sql server", "clickhouse",
    "database indexing", "query optimization", "acid transactions", "data modeling",
    "migrations", "connection pooling", "caching", "read replicas", "sharding",
    # Messaging & Streaming
    "kafka", "apache kafka", "rabbitmq", "sqs", "sns", "nats", "pubsub", "message queues",
    "event streaming", "dead-letter queues", "retry policies",
    # Cloud & DevOps
    "aws", "amazon web services", "azure", "gcp", "google cloud", "docker", "containerization",
    "kubernetes", "k8s", "helm", "terraform", "infrastructure as code", "iac", "ansible",
    "ci/cd", "continuous integration", "continuous deployment", "github actions", "gitlab ci",
    "jenkins", "argocd", "nginx", "load balancing", "auto-scaling", "linux", "ec2", "ecs",
    "eks", "s3", "rds", "lambda", "vpc", "iam", "cloudwatch", "route 53", "ecs fargate",
    # Observability & Reliability
    "prometheus", "grafana", "opentelemetry", "datadog", "sentry", "elk stack", "logging",
    "structured logging", "distributed tracing", "monitoring", "alerting", "observability",
    "high availability", "fault tolerance", "disaster recovery", "sla", "slo", "sli",
    "incident response", "incident management", "performance tuning", "latency optimization",
    "horizontal scaling", "pagerduty", "istio", "gitops", "chaos engineering", "finops",
    "sre", "blue-green deployment", "canary deployments", "circuit breaker",
    "site reliability engineering",
    # Security & Compliance (critical for FinTech / MENA enterprise tech)
    "oauth2", "oidc", "jwt", "rbac", "tls", "ssl", "encryption", "secrets management",
    "vault", "aws secrets manager", "owasp", "api security", "pci-dss", "soc 2", "gdpr",
    "kyc", "aml", "fraud detection", "audit logging", "zero trust", "penetration testing",
    "static analysis", "sast", "dast", "webhook signatures",
    # Testing & Quality
    "pytest", "unit testing", "integration testing", "end-to-end testing", "tdd",
    "test-driven development", "bdd", "load testing", "locust", "k6", "jmeter", "postman",
    "contract testing", "mocking", "code coverage", "code review", "sonarqube", "mypy",
    "ruff", "linting", "type hints", "static typing",
    # Data, Analytics & ML / Applied AI
    "pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "xgboost", "lightgbm",
    "spark", "pyspark", "airflow", "dbt", "snowflake", "bigquery", "etl", "elt",
    "data pipelines", "feature engineering", "mlops", "mlflow", "vector databases",
    "vector search", "qdrant", "pgvector", "hugging face", "transformers", "vllm",
    "onnx", "lora", "fine-tuning", "evaluation harness", "prompt engineering",
    "weights & biases", "cuda", "model serving", "rag", "embeddings", "llm", "nlp",
    "a/b testing", "statistics", "quantization", "guardrails",
    # Architecture & Engineering Process
    "system design", "clean architecture", "domain-driven design", "ddd", "solid principles",
    "design patterns", "technical documentation", "adr", "agile", "scrum", "kanban",
    "jira", "confluence", "git", "version control", "mentorship", "cross-functional collaboration",
    "stakeholder communication", "production support", "on-call", "capacity planning",
    "payment gateway", "payment apis", "fintech", "reconciliation", "ledger systems",
    "multi-tenant saas", "saas", "scalability", "microservices architecture",
)

# Canonical bidirectional synonym / acronym clusters
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("kubernetes", "k8s", "container orchestration"),
    ("docker", "containerization", "containers"),
    ("ci/cd", "continuous integration", "continuous deployment", "continuous integration/continuous deployment"),
    ("aws", "amazon web services"),
    ("gcp", "google cloud", "google cloud platform"),
    ("postgresql", "postgres"),
    ("rest", "restful apis", "rest apis", "restful api"),
    ("iac", "infrastructure as code", "terraform"),
    ("tdd", "test-driven development"),
    ("ddd", "domain-driven design"),
    ("kafka", "apache kafka"),
    ("microservices", "microservices architecture"),
    ("oauth2", "oauth 2.0", "oauth"),
    ("jwt", "json web tokens"),
    ("rbac", "role-based access control"),
    ("observability", "monitoring", "telemetry"),
    ("opentelemetry", "otel", "distributed tracing"),
    ("unit testing", "automated testing", "pytest"),
    ("high availability", "ha", "fault tolerance"),
    ("payment apis", "payment gateway", "payment processing"),
    ("golang", "go"),
    ("async", "asynchronous programming", "asyncio"),
    ("event-driven architecture", "event-driven", "message queues"),
    ("pci-dss", "pci dss", "pci compliance"),
    ("node.js", "nodejs"),
    ("next.js", "nextjs"),
    ("vue.js", "vuejs"),
    ("scikit-learn", "sklearn"),
    ("aws ecs", "ecs", "elastic container service"),
    ("aws eks", "eks", "elastic kubernetes service"),
    ("sre", "site reliability engineering"),
    ("gitops", "argocd"),
    ("canary deployments", "canary releases"),
    ("blue-green deployment", "blue-green deployments"),
    ("wcag", "accessibility"),
    ("ssr", "server-side rendering"),
    ("rag", "retrieval-augmented generation"),
    ("llm", "llms", "large language models"),
    ("vector search", "vector databases", "pgvector", "qdrant"),
    ("hugging face", "huggingface", "transformers"),
    ("fine-tuning", "lora"),
    ("weights & biases", "wandb"),
)

# Deterministic implied/hidden keyword graph (augments LLM extraction)
IMPLIED_SKILL_GRAPH: dict[str, tuple[str, ...]] = {
    "fastapi": ("OpenAPI", "Pydantic", "Asyncio", "RESTful APIs", "Pytest"),
    "django": ("RESTful APIs", "ORM", "PostgreSQL", "Pytest", "Migrations"),
    "flask": ("RESTful APIs", "SQLAlchemy", "Pytest", "WSGI"),
    "python": ("Pytest", "Type Hints", "Linting", "Virtual Environments"),
    "docker": ("Containerization", "CI/CD", "Linux", "Multi-stage Builds"),
    "aws": ("IAM", "RDS", "S3", "VPC", "CloudWatch", "Terraform", "Auto-scaling"),
    "kubernetes": ("Helm", "Auto-scaling", "Health Checks", "Container Orchestration"),
    "postgresql": ("Database Indexing", "Query Optimization", "ACID Transactions", "Migrations", "Connection Pooling"),
    "microservices": ("Distributed Tracing", "Observability", "API Gateway", "Circuit Breaker", "System Design", "Event-Driven Architecture"),
    "payment": ("Idempotency", "Webhook Signatures", "PCI-DSS", "Audit Logging", "Reconciliation", "Encryption"),
    "fintech": ("PCI-DSS", "OAuth2", "JWT", "RBAC", "Audit Logging", "Idempotency", "High Availability"),
    "high availability": ("Load Balancing", "Auto-scaling", "Fault Tolerance", "Prometheus", "Grafana", "SLO"),
    "kafka": ("Event-Driven Architecture", "Dead-Letter Queues", "Retry Policies", "Message Queues"),
    "redis": ("Caching", "Rate Limiting", "Low-Latency Optimization"),
    "react": ("TypeScript", "RESTful APIs", "State Management", "Responsive Design", "Jest", "Playwright", "Core Web Vitals", "WCAG"),
    "next.js": ("SSR", "TypeScript", "Core Web Vitals", "Playwright", "CI/CD", "Tailwind CSS"),
    "node.js": ("TypeScript", "RESTful APIs", "PostgreSQL", "Docker", "Jest", "Prisma"),
    "typescript": ("React", "Node.js", "Jest", "ESLint", "Design Systems"),
    "pytorch": ("ONNX", "Hugging Face", "MLOps", "MLflow", "CUDA", "Model Serving"),
    "llm": ("RAG", "Vector Search", "Prompt Engineering", "Evaluation Harness", "vLLM", "LoRA", "Guardrails"),
    "rag": ("Embeddings", "Vector Search", "Qdrant", "pgvector", "Evaluation Harness", "FastAPI"),
    "terraform": ("Infrastructure as Code", "GitOps", "AWS", "IAM", "VPC", "State Management"),
    "grafana": ("Prometheus", "OpenTelemetry", "Alerting", "SLO", "Incident Management"),
    "sre": ("SLO", "SLI", "Error Budgets", "Incident Management", "PagerDuty", "Chaos Engineering", "FinOps", "Observability"),
    "argocd": ("GitOps", "Kubernetes", "Helm", "Canary Deployments", "Blue-Green Deployment"),
    "saas": ("Multi-tenant SaaS", "RBAC", "OAuth2", "CI/CD", "Monitoring"),
    "ci/cd": ("GitHub Actions", "Automated Testing", "Code Review", "Static Analysis"),
    "machine learning": ("MLOps", "Feature Engineering", "A/B Testing", "Model Evaluation"),
    "data pipeline": ("Airflow", "ETL", "Data Modeling", "Monitoring"),
}

STRONG_ACTION_VERBS: frozenset[str] = frozenset({
    "architected", "built", "designed", "developed", "engineered", "implemented",
    "led", "migrated", "optimized", "reduced", "scaled", "deployed", "automated",
    "integrated", "refactored", "delivered", "established", "hardened", "improved",
    "launched", "orchestrated", "streamlined", "configured", "instrumented",
    "secured", "accelerated", "containerized", "mentored", "collaborated", "cut",
    "increased", "maintained", "monitored", "validated", "authored", "containerized",
})

BENCHMARK_SECTIONS: tuple[str, ...] = (
    "summary",
    "skills",
    "experience",
    "projects",
    "education",
)

SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    "summary": ("summary", "professional summary", "profile", "objective", "about"),
    "skills": ("skills", "technical skills", "core competencies", "technologies", "tech stack"),
    "experience": ("experience", "work experience", "employment", "professional experience", "career history"),
    "projects": ("projects", "selected projects", "key projects", "personal projects", "engineering projects"),
    "education": ("education", "academic background", "academics", "qualifications"),
}


def find_catalog_skills(text: str) -> list[str]:
    """Extract canonical tech skills present in text using word-boundary matching."""
    low = text.lower()
    found: list[str] = []
    seen: set[str] = set()
    # Match longer phrases first
    for skill in sorted(TECH_SKILLS_CATALOG, key=len, reverse=True):
        pattern = r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])"
        if re.search(pattern, low):
            if skill not in seen:
                seen.add(skill)
                found.append(skill)
    return found


def get_aliases_for_term(term: str) -> list[str]:
    """Return canonical synonyms/acronyms for a term."""
    low = term.strip().lower()
    aliases: set[str] = set()
    for group in SYNONYM_GROUPS:
        if low in group:
            for item in group:
                if item != low:
                    aliases.add(item)
    return sorted(aliases)


def infer_implied_skills(jd_text: str, existing_explicit: list[str]) -> list[tuple[str, str]]:
    """Deterministically infer hidden/implicit ATS skills from JD context."""
    hay = jd_text.lower()
    explicit_low = {s.lower() for s in existing_explicit}
    inferred: list[tuple[str, str]] = []
    seen: set[str] = set()
    for trigger, targets in IMPLIED_SKILL_GRAPH.items():
        if re.search(r"(?<![a-z0-9])" + re.escape(trigger) + r"(?![a-z0-9])", hay):
            for tgt in targets:
                tl = tgt.lower()
                if tl not in explicit_low and tl not in seen and tl not in hay:
                    seen.add(tl)
                    inferred.append((tgt, f"Commonly screened alongside '{trigger}' in tech ATS filters"))
    return inferred


def detect_sections(resume_text: str) -> dict[str, bool]:
    """Detect presence of core ATS sections."""
    lines = [ln.strip().lower().strip(":#*- ") for ln in resume_text.splitlines() if ln.strip()]
    present: dict[str, bool] = {}
    for canonical, aliases in SECTION_ALIASES.items():
        present[canonical] = any(
            ln == alias or ln.startswith(alias + " ") or (len(ln) < 42 and alias in ln)
            for ln in lines
            for alias in aliases
        )
    return present


def compute_structural_rubric(resume_text: str) -> dict[str, object]:
    """Compute MENA & global enterprise tech ATS structural quality rubric."""
    sections = detect_sections(resume_text)
    has_email = bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", resume_text))
    has_phone = bool(re.search(r"(?:\+?\d[\d\s\-()]{7,}\d)", resume_text))
    has_links = bool(re.search(r"(github\.com|linkedin\.com|https?://)", resume_text, re.I))

    bullet_lines = [
        re.sub(r"^\s*[-*•●]\s*", "", ln).strip()
        for ln in resume_text.splitlines()
        if re.match(r"^\s*[-*•●]\s+\S+", ln)
    ]
    quantified = sum(1 for b in bullet_lines if re.search(r"\b\d+(?:\.\d+)?(%|x|\+|ms|s|k|m|req|rps|qps|hrs|days)?\b", b, re.I))
    action_led = sum(
        1 for b in bullet_lines
        if b.split() and re.sub(r"[^a-z]", "", b.split()[0].lower()) in STRONG_ACTION_VERBS
    )

    bullet_total = max(len(bullet_lines), 1)
    quant_ratio = quantified / bullet_total
    action_ratio = action_led / bullet_total
    sections_count = sum(1 for v in sections.values() if v)

    score = 0.0
    score += (sections_count / len(BENCHMARK_SECTIONS)) * 45.0
    score += 10.0 if has_email else 0.0
    score += 5.0 if has_phone else 0.0
    score += 5.0 if has_links else 0.0
    score += min(quant_ratio / 0.50, 1.0) * 17.5
    score += min(action_ratio / 0.65, 1.0) * 17.5

    return {
        "score_100": round(min(score, 100.0), 2),
        "sections_present": sections,
        "sections_count": sections_count,
        "sections_total": len(BENCHMARK_SECTIONS),
        "has_email": has_email,
        "has_phone": has_phone,
        "has_links": has_links,
        "bullet_count": len(bullet_lines),
        "quantified_bullets": quantified,
        "quantified_ratio_pct": round(quant_ratio * 100.0, 1),
        "action_verb_bullets": action_led,
        "action_verb_ratio_pct": round(action_ratio * 100.0, 1),
    }
