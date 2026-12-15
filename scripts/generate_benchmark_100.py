"""Generate a deterministic 100-pair multi-section resume/JD benchmark dataset."""
from __future__ import annotations

import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from app.services.skills_service import extract_skills_from_text

# 10 engineering domains x 10 distinct multi-section candidate profiles = 100 labeled pairs.
# Each resume has multiple long sections (Summary, Leadership, Experience, Projects, Skills, Education)
# and each JD specifies exact role requirements + differentiating skills + niche project skills
# so Before (flat unchunked dense) vs After (section-split hybrid dense + BM25) can be benchmarked honestly.

DOMAIN_SPECS = [
    (
        "Python Backend",
        ["python", "fastapi", "postgresql", "redis", "docker"],
        ["kubernetes", "terraform", "kafka"],
        [
            ("celery", "orchestrated Celery distributed task queues with Redis broker for invoice jobs"),
            ("postgresql", "tuned PostgreSQL table partitioning and PgBouncer pooling for ledgers"),
            ("fastapi", "built 4 async billing microservices in FastAPI handling 30k RPM"),
            ("docker", "authored multi-stage Docker container builds and Compose environments"),
            ("django", "migrated legacy Django ORM endpoints to high-throughput async APIs"),
            ("graphql", "designed federated Strawberry GraphQL schemas over Python backends"),
            ("pytest", "authored 350 PyTest integration specs testing idempotent retries"),
            ("flask", "built 4 APIs for a college portal using Flask and SQLite migrations"),
            ("grpc", "implemented internal Protobuf gRPC microservices using Python asyncio"),
            ("sqlalchemy", "refactored SQLAlchemy async queries cutting P99 API latency by 42%"),
        ],
    ),
    (
        "Frontend UI",
        ["react", "typescript", "next.js", "tailwind", "graphql"],
        ["react native", "svelte", "webpack"],
        [
            ("next.js", "architected server-rendered Next.js storefronts lifting Core Web Vitals"),
            ("react", "built reusable React component libraries with TypeScript strict mode"),
            ("tailwind", "standardized Tailwind CSS design tokens across 40 dashboard views"),
            ("typescript", "migrated 80k lines of legacy JavaScript into strict TypeScript"),
            ("graphql", "implemented Apollo GraphQL normalized caching for streaming dashboards"),
            ("redux", "managed complex multi-step form state using Redux Toolkit and React"),
            ("cypress", "created deterministic Cypress end-to-end checkout test suites"),
            ("jest", "reached 92% Jest and Testing Library coverage on design system primitives"),
            ("accessibility", "led WCAG 2.1 AA keyboard navigation audits across web modals"),
            ("css", "engineered responsive CSS Grid and subgrid layouts for tablet/mobile"),
        ],
    ),
    (
        "ML & NLP",
        ["python", "pytorch", "transformers", "langchain", "faiss"],
        ["kubeflow", "triton", "pinecone"],
        [
            ("langchain", "built two-stage RAG pipelines using LangChain and FAISS indexes"),
            ("pytorch", "fine-tuned domain bi-encoders in PyTorch with mixed precision"),
            ("transformers", "adapted HuggingFace Transformers models with LoRA for legal NER"),
            ("faiss", "deployed FAISS HNSW indexes serving sub-15ms vector lookups"),
            ("spacy", "trained custom spaCy NER components extracting clinical entities"),
            ("huggingface", "benchmarked open-weights embedding checkpoints hosted on HuggingFace"),
            ("nltk", "implemented sentence tokenization and corpus cleaning with NLTK"),
            ("rag", "designed citation-verified RAG workflows with verbatim quote verification"),
            ("lora", "compressed parameter-efficient LoRA adapters in PyTorch for 8GB GPUs"),
            ("evaluation", "built MRR and Precision@K retrieval benchmarks in Python for RAG tuning"),
        ],
    ),
    (
        "DevOps & Cloud",
        ["kubernetes", "docker", "terraform", "aws", "prometheus"],
        ["azure", "gcp", "istio"],
        [
            ("kubernetes", "managed multi-AZ AWS EKS Kubernetes clusters with Helm rollouts"),
            ("terraform", "codified VPC, RDS, and IAM modules in Terraform state workspaces"),
            ("docker", "hardened distroless Docker images with automated Trivy CVE checks"),
            ("prometheus", "configured Prometheus alerting rules and Grafana latency SLO dashboards"),
            ("jenkins", "maintained declarative Jenkins CI/CD pipelines across 25 services"),
            ("ansible", "automated Linux bastion hardening and zero-downtime Ansible patching"),
            ("github actions", "authored reusable GitHub Actions release workflows for microservices"),
            ("aws", "reduced AWS EC2 and S3 egress spend by 28% via Spot scaling"),
            ("nginx", "tuned Nginx reverse proxy rate limiting and mTLS termination"),
            ("bash", "wrote Bash smoke-test harnesses validating blue-green ECS deployments"),
        ],
    ),
    (
        "Data Engineering",
        ["python", "sql", "airflow", "snowflake", "kafka"],
        ["databricks", "redshift", "bigquery"],
        [
            ("airflow", "orchestrated 60 daily Airflow ETL DAGs loading Parquet lakehouses"),
            ("snowflake", "modeled star-schema Snowflake warehouses cutting compute credits by 35%"),
            ("kafka", "built Kafka streaming consumers ingesting 150k clickstream events/min"),
            ("pyspark", "tuned PySpark shuffle partitions processing 8TB daily raw logs"),
            ("dbt", "modularized SQL transformation tests and lineage documentation via dbt"),
            ("postgresql", "configured Debezium CDC replication from PostgreSQL into Snowflake"),
            ("python", "engineered Pydantic-validated Python ingestion connectors for SaaS"),
            ("sql", "wrote window-function SQL aggregations powering revenue cohort KPIs"),
            ("lakehouse", "standardized medallion bronze-silver-gold Delta tables in SQL"),
            ("dead-letter", "implemented Kafka dead-letter retry topics for malformed JSON events"),
        ],
    ),
    (
        "Java Enterprise",
        ["java", "spring boot", "hibernate", "mysql", "microservices"],
        ["quarkus", "openshift", "oracle"],
        [
            ("spring boot", "architected Spring Boot payment APIs with OAuth2 resource servers"),
            ("hibernate", "eliminated N+1 Hibernate ORM queries across core banking endpoints"),
            ("java", "led Java 17 LTS virtual-thread migrations across 18 backend services"),
            ("kafka", "implemented idempotent Kafka consumers for ledger reconciliation"),
            ("mysql", "tuned MySQL composite indexes handling 12k writes per second"),
            ("microservices", "decomposed a legacy monolith into domain-bounded Spring Boot APIs"),
            ("rest", "standardized OpenAPI 3 REST contracts and Maven integration gates"),
            ("docker", "containerized JVM services with Jib and layered Docker images"),
            ("spring", "configured Spring Cloud Resilience4j circuit breakers against timeouts"),
            ("junit", "established contract testing and JUnit 5 suites for banking APIs"),
        ],
    ),
    (
        "Cybersecurity",
        ["linux", "splunk", "python", "cryptography"],
        ["crowdstrike", "ghidra", "cissp"],
        [
            ("splunk", "authored Splunk SIEM correlation detections catching credential stuffing"),
            ("linux", "enforced CIS benchmark Linux hardening and auditd kernel rules"),
            ("cryptography", "audited TLS 1.3 cipher suites and KMS envelope key rotation"),
            ("python", "wrote automated Python vulnerability scanners parsing Nmap XML"),
            ("penetration", "executed web API penetration tests uncovering IDOR and SSRF flaws"),
            ("wireshark", "inspected Wireshark packet captures to isolate C2 beaconing"),
            ("iam", "designed least-privilege AWS IAM policies and SAML SSO session rules"),
            ("firewalls", "configured stateful perimeter firewall policies and Suricata IDS rules"),
            ("burp suite", "validated OAuth2 redirect flows manually via Burp Suite Pro"),
            ("soc", "led SOC incident triage playbooks cutting MTTR from 4h to 35m"),
        ],
    ),
    (
        "Mobile Engineering",
        ["swift", "kotlin", "sqlite", "git"],
        ["flutter", "react native", "webrtc"],
        [
            ("swift", "built offline-first consumer banking flows in Swift and UIKit"),
            ("swiftui", "migrated legacy iOS screens to declarative SwiftUI and Combine"),
            ("kotlin", "engineered Android features with Kotlin Coroutines and MVVM"),
            ("jetpack compose", "shipped smooth animated UI feeds in Jetpack Compose"),
            ("sqlite", "built encrypted local caches over Room and SQLite WAL mode"),
            ("rest", "implemented OAuth token-refreshing REST interceptors and sync"),
            ("performance", "cut cold startup latency by 38% across iOS and Android builds"),
            ("git", "established Fastlane CI/CD release lanes triggered by Git tags"),
            ("coredata", "resolved background CoreData merge conflicts during offline sync"),
            ("xcode", "profiled retain cycles with Xcode Instruments and LeakCanary"),
        ],
    ),
    (
        "QA & SDET",
        ["python", "jira", "jenkins", "docker"],
        ["appium", "jmeter", "k6"],
        [
            ("pytest", "built parallel PyTest API verification suites running in Docker"),
            ("selenium", "maintained page-object Selenium WebDriver grids across browsers"),
            ("cypress", "converted manual smoke checklists into deterministic Cypress specs"),
            ("jenkins", "wired Jenkins PR quality gates blocking merges on regressions"),
            ("jira", "automated Jira defect triage tagging failing commit hashes cleanly"),
            ("docker", "orchestrated ephemeral Docker test harnesses on every pull request"),
            ("python", "created synthetic test-data factories in Python for edge-case QA"),
            ("ci/cd", "cut regression suite runtime from 18 hours down to 25 minutes"),
            ("postman", "authored Newman Postman collection assertions for REST APIs"),
            ("tdd", "coached product squads on TDD contract tests prior to rollout"),
        ],
    ),
    (
        "Data Science",
        ["python", "pandas", "numpy", "scikit-learn", "sql", "machine learning"],
        ["tableau", "spark", "r"],
        [
            ("scikit-learn", "trained gradient-boosted churn models in Scikit-learn (0.89 AUC)"),
            ("pandas", "built vectorized Pandas feature pipelines across 40M transactions"),
            ("numpy", "implemented NumPy Monte Carlo simulations for pricing elasticity"),
            ("sql", "wrote cohort retention SQL queries feeding weekly experiment reviews"),
            ("machine learning", "deployed calibrated machine learning propensity models in production"),
            ("matplotlib", "delivered Matplotlib and Seaborn residual diagnostics for stakeholders"),
            ("seaborn", "visualized multi-segment A/B test lift distributions with Seaborn"),
            ("python", "packaged reusable Python scoring pipelines with schema checks"),
            ("experimentation", "designed stratified A/B power tests for checkout pricing changes"),
            ("nlp", "clustered customer support tickets via Python embeddings and HDBSCAN"),
        ],
    ),
]


def build_100_samples():
    dataset = []
    for dom_idx, (domain, core_skills, diff_skills, variants) in enumerate(DOMAIN_SPECS):
        start_num = dom_idx * 10 + 1

        for v_idx, (focus_skill, project_clause) in enumerate(variants):
            num = start_num + v_idx
            cand_id = f"cand_b{num:03d}"

            # Long realistic multi-section resume where boilerplate spans top sections
            # while the candidate's differentiating achievement sits deep inside Projects.
            resume_text = (
                f"Summary\n"
                f"Results-driven engineering professional with {3 + (v_idx % 5)} years building reliable enterprise platforms, "
                f"collaborating across agile product teams, writing documentation, and mentoring junior teammates.\n\n"
                f"Leadership\n"
                f"Led sprint retrospectives, architecture design reviews, stakeholder updates, and quarterly roadmap planning "
                f"while maintaining high engineering standards across distributed teams.\n\n"
                f"Experience\n"
                f"{domain} Engineer | {2021 + (v_idx % 3)} - Present\n"
                f"- Owned end-to-end delivery, code reviews, monitoring, and production incident response.\n"
                f"- Collaborated on core {', '.join(core_skills[:3])} services and agile sprint deliverables.\n\n"
                f"Projects\n"
                f"- Signature Build ({focus_skill}): Directly {project_clause}.\n\n"
                f"Technical Skills\n"
                f"{', '.join(core_skills)}, {focus_skill}, git, agile\n\n"
                f"Education\n"
                f"B.Tech in Computer Science and Engineering\n"
            )

            # Query specifically targets both the domain stack AND the differentiating project skill,
            # plus differentiating skills so missing-skills recall is genuinely testable!
            jd_text = (
                f"Hiring a {domain} specialist experienced in {', '.join(core_skills[:4])} "
                f"who has hands-on delivery specifically with {focus_skill} ({project_clause[:55]}). "
                f"Required bonus experience: {', '.join(diff_skills)}."
            )

            extracted = extract_skills_from_text(resume_text)
            missing = [s for s in diff_skills if s not in extracted]

            dataset.append(
                {
                    "id": f"bench_{num:03d}",
                    "candidate_id": cand_id,
                    "candidate_name": f"Candidate {num:03d} - {domain} ({focus_skill})",
                    "domain": domain,
                    "resume": resume_text,
                    "job_description": jd_text,
                    "expected_top_matches": [cand_id],
                    "expected_missing_skills": missing,
                }
            )
    return dataset


def main() -> None:
    samples = build_100_samples()
    out_path = os.path.join(PROJECT_ROOT, "evals", "benchmark_100.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(samples, fh, indent=2)
    print(f"Generated {len(samples)} multi-section benchmark pairs -> {out_path}")


if __name__ == "__main__":
    main()
