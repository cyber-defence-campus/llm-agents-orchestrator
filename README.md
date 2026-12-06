# Agent Orchestrator

FastAPI service for managing hierarchical LLM agents. It stores agent state and
events in Redis and can delegate tool execution to the separate sandbox runtime.
The service entry point is [main.py](main.py) and the shared Python library is
[agent_framework](src/agent_framework/).

## Start here

| Topic | Guide |
| --- | --- |
| Service API | [FastAPI entry point](main.py) |
| Runtime configuration | [Environment example](.env.example) |
| Tool selection and metadata | [Tool registry guide](src/agent_framework/tools/README.md) |

## Setup

The Docker stack requires Docker Compose. Local Python development requires
Python 3.11 or newer and Poetry. Use [.env.example](.env.example) for the
configuration layout. Select a LiteLLM model with `AGENT_MODEL` and configure
credentials for that model's provider when exercising model calls. The
[standalone Compose file](docker-compose.yml) lists the variables it passes
to the container.

```sh
make run
make logs
curl --fail http://localhost:8083/health
```

The default host port is 8083. The running service exposes its request schemas
at `/docs` and `/openapi.json`. For local source development, use
`make dev-install` and `make run-local` with an existing Redis. Set
`REDIS_HOST=localhost` in the local environment file when Redis is on the host.

The optional `make run-with-sandbox` profile builds from the sibling
`llm-agents-sandbox-runtime` checkout and enables the sandbox integration.
`make stop` removes the Compose stack and its named volumes, including the
local Redis data volume.

## Verification

Use `make test` for the parallel Python suite or `make test-serial` for a
sequential run. The [Makefile](Makefile) defines the sibling source paths used
by integration tests.

## API

[main.py](main.py) defines the agent lifecycle, status, messages and service
health API. The standalone agent request uses `POST /agents/simple` with a
`name` and a `task`. Platform clients use `POST /agents` with an
`agent_config` and `job_config`. The optional [terminal client](cli.py) reads
and manages agents through the same API.

## Extension points

The prompt loader reads extra source directories from `AGENT_PROMPT_PATHS`.
The [tool registry guide](src/agent_framework/tools/README.md) documents tool
metadata and capability selection. The [license](LICENSE) covers this repository.
