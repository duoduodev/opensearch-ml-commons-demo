#!/usr/bin/env python3
"""Provision and test an OpenAI-compatible LLM connector."""

from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import sys
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import urlsplit

from local_model import load_dotenv, request, wait_for_task


DEFAULT_MAX_TOKENS = 256
ACTIVE_MODEL_STATES = {"DEPLOYED", "PARTIALLY_DEPLOYED", "DEPLOYING"}


def setting(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise SystemExit(f"Set {name} in .env (see .env.example).")
    return value


def configuration() -> dict[str, str]:
    base_url = os.getenv("AIVEN_AI_API_BASE", "").strip() or setting("LLM_BASE_URL")
    base_url = base_url.rstrip("/").removesuffix("/chat/completions")
    parsed_url = urlsplit(base_url)
    if parsed_url.scheme != "https" or not parsed_url.hostname:
        raise SystemExit(
            "The LLM API base must be an HTTPS URL reachable from the Aiven cluster."
        )

    return {
        "base_url": base_url,
        "model": os.getenv("AIVEN_AI_MODEL", "").strip() or setting("LLM_MODEL_NAME"),
        "api_key": os.getenv("AIVEN_AI_API_KEY", "").strip() or setting("LLM_API_KEY"),
        "connector_name": os.getenv("LLM_CONNECTOR_NAME", "openai-compatible-llm"),
        "remote_model_name": os.getenv("LLM_REMOTE_MODEL_NAME", "openai-compatible-chat"),
    }


def allowlist_regex(base_url: str) -> str:
    return f"^{re.escape(base_url)}/.*$"


def local_endpoint_test(config: dict[str, str], prompt: str) -> str:
    body = json.dumps(
        {
            "model": config["model"],
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": DEFAULT_MAX_TOKENS,
            "stream": False,
        }
    ).encode()
    req = urllib.request.Request(
        f"{config['base_url']}/chat/completions",
        data=body,
        method="POST",
        headers={
            "Authorization": f"Bearer {config['api_key']}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(
            req, context=ssl.create_default_context(), timeout=60
        ) as response:
            result = json.load(response)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        raise SystemExit(f"LLM endpoint returned HTTP {error.code}: {detail}") from error
    except urllib.error.URLError as error:
        raise SystemExit(f"Cannot reach LLM endpoint: {error.reason}") from error

    try:
        choice = result["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise SystemExit("Endpoint returned an unexpected chat response.") from error

    if content is None:
        finish_reason = choice.get("finish_reason", "unknown")
        raise SystemExit(
            f"The chat endpoint accepted the request but returned no visible text "
            f"(finish_reason={finish_reason}). If it reached the token limit, "
            f"increase DEFAULT_MAX_TOKENS."
        )

    return content


def connectors() -> list[dict[str, Any]]:
    result = request(
        "POST",
        "/_plugins/_ml/connectors/_search",
        {"size": 100, "query": {"match_all": {}}},
    )
    return [
        {
            "connector_id": hit["_id"],
            "name": hit["_source"].get("name"),
            "description": hit["_source"].get("description"),
        }
        for hit in result["hits"]["hits"]
    ]


def create_connector(config: dict[str, str]) -> tuple[str, bool]:
    existing = [
        connector
        for connector in connectors()
        if connector["name"] == config["connector_name"]
    ]
    if len(existing) > 1:
        raise SystemExit(f"Multiple connectors named {config['connector_name']!r} found.")
    if existing:
        connector_id = existing[0]["connector_id"]
        print(f"Using existing connector: {connector_id}", file=sys.stderr)
        return connector_id, False

    result = request(
        "POST",
        "/_plugins/_ml/connectors/_create",
        {
            "name": config["connector_name"],
            "description": "OpenAI-compatible connector to Aiven AI Gateway",
            "version": 1,
            "protocol": "http",
            "parameters": {
                "endpoint": config["base_url"],
                "model": config["model"],
                "temperature": 0,
                "max_tokens": DEFAULT_MAX_TOKENS,
            },
            "credential": {"api_key": config["api_key"]},
            "actions": [
                {
                    "action_type": "predict",
                    "method": "POST",
                    "url": "${parameters.endpoint}/chat/completions",
                    "headers": {
                        "Authorization": "Bearer ${credential.api_key}",
                        "Content-Type": "application/json",
                    },
                    "request_body": (
                        '{"model":"${parameters.model}",'
                        '"messages":[{"role":"user",'
                        '"content":"${parameters.prompt}"}],'
                        '"temperature":${parameters.temperature},'
                        '"max_tokens":${parameters.max_tokens},'
                        '"stream":false}'
                    ),
                }
            ],
            "client_config": {
                "connection_timeout": 10,
                "read_timeout": 60,
                "max_retry_times": 1,
            },
        },
    )
    return result["connector_id"], True


def find_model_id(config: dict[str, str]) -> str | None:
    name = config["remote_model_name"]
    result = request(
        "POST",
        "/_plugins/_ml/models/_search",
        {"size": 2, "query": {"term": {"name.keyword": name}}},
    )
    matches = result["hits"]["hits"]
    if len(matches) > 1:
        raise SystemExit(f"Multiple models named {name!r} found.")
    return matches[0]["_id"] if matches else None


def register_model(config: dict[str, str], connector_id: str) -> str:
    model_id = find_model_id(config)
    if model_id is not None:
        model = request("GET", f"/_plugins/_ml/models/{model_id}")
        if model.get("connector_id") != connector_id:
            raise SystemExit(
                f"Model {model_id} uses connector {model.get('connector_id')!r}. "
                f"Expected {connector_id!r}. Check LLM_CONNECTOR_NAME and "
                "LLM_REMOTE_MODEL_NAME."
            )
        print(f"Using existing remote model: {model_id}", file=sys.stderr)
        return model_id

    result = request(
        "POST",
        "/_plugins/_ml/models/_register",
        {
            "name": config["remote_model_name"],
            "function_name": "remote",
            "description": f"{config['model']} through an OpenAI-compatible API",
            "connector_id": connector_id,
        },
    )
    if "model_id" in result:
        return result["model_id"]

    task = wait_for_task(result["task_id"])
    if "model_id" not in task:
        raise SystemExit("Model registration finished without returning a model ID.")
    return task["model_id"]


def deploy_model(model_id: str) -> None:
    model = request("GET", f"/_plugins/_ml/models/{model_id}")
    if model.get("model_state") == "DEPLOYED":
        print(f"Model is already deployed: {model_id}", file=sys.stderr)
        return

    result = request("POST", f"/_plugins/_ml/models/{model_id}/_deploy")
    wait_for_task(result["task_id"])


def rotate_connector_key(
    connector_id: str, model_id: str, api_key: str
) -> None:
    result = request(
        "POST",
        "/_plugins/_ml/models/_search",
        {
            "size": 1,
            "query": {
                "bool": {
                    "filter": [
                        {"term": {"connector_id": connector_id}},
                        {"terms": {"model_state": sorted(ACTIVE_MODEL_STATES)}},
                    ],
                    "must_not": [{"ids": {"values": [model_id]}}],
                }
            },
        },
    )
    other_models = result["hits"]["hits"]
    if other_models:
        raise SystemExit(
            f"Connector {connector_id} is also in use by model "
            f"{other_models[0]['_id']}. Undeploy the other models sharing "
            "this connector before rotating its key."
        )

    model = request("GET", f"/_plugins/_ml/models/{model_id}")
    state = model.get("model_state")
    if state == "DEPLOYING":
        raise SystemExit(f"Model {model_id} is deploying. Retry once it settles.")

    if state in {"DEPLOYED", "PARTIALLY_DEPLOYED"}:
        result = request("POST", f"/_plugins/_ml/models/{model_id}/_undeploy")
        if result.get("task_id"):
            wait_for_task(result["task_id"])

    request(
        "PUT",
        f"/_plugins/_ml/connectors/{connector_id}",
        {"credential": {"api_key": api_key}},
    )
    print(f"Updated credential for connector: {connector_id}", file=sys.stderr)


def predict(model_id: str, prompt: str) -> dict[str, Any]:
    return request(
        "POST",
        f"/_plugins/_ml/models/{model_id}/_predict",
        {
            "parameters": {
                "prompt": prompt,
                "temperature": 0,
                "max_tokens": DEFAULT_MAX_TOKENS,
            }
        },
    )


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command",
        choices=("config", "allowlist", "endpoint-test", "connectors", "provision", "test"),
    )
    parser.add_argument(
        "--prompt",
        default="Explain hybrid search in one concise sentence.",
    )
    parser.add_argument(
        "--rotate-key",
        action="store_true",
        help="Update the stored API key when provisioning an existing connector.",
    )
    args = parser.parse_args()
    if args.rotate_key and args.command != "provision":
        parser.error("--rotate-key requires the provision command")

    config = configuration()

    if args.command == "config":
        print(
            json.dumps(
                {
                    "base_url": config["base_url"],
                    "model": config["model"],
                    "connector_name": config["connector_name"],
                    "remote_model_name": config["remote_model_name"],
                    "api_key_configured": True,
                },
                indent=2,
            )
        )
        return

    if args.command == "allowlist":
        print(
            json.dumps(
                {
                    "aiven_advanced_configuration": {
                        "opensearch.ml_commons_trusted_connector_endpoints_regex": [
                            allowlist_regex(config["base_url"])
                        ]
                    }
                },
                indent=2,
            )
        )
        return

    if args.command == "endpoint-test":
        print(local_endpoint_test(config, args.prompt))
        return

    if args.command == "connectors":
        print(json.dumps(connectors(), indent=2))
        return

    if args.command == "provision":
        model_id = find_model_id(config) if args.rotate_key else None

        if model_id is not None:
            model = request("GET", f"/_plugins/_ml/models/{model_id}")
            connector_id = model.get("connector_id")
            if not connector_id:
                raise SystemExit(f"Model {model_id} has no standalone connector.")

            connector = request("GET", f"/_plugins/_ml/connectors/{connector_id}")
            parameters = connector.get("parameters") or {}
            endpoint = (parameters.get("endpoint") or "").rstrip("/")
            if endpoint != config["base_url"] or parameters.get("model") != config["model"]:
                raise SystemExit(
                    f"Connector {connector_id} does not match the configured "
                    "gateway endpoint and model."
                )

            print(
                f"Using connector attached to model {model_id}: {connector_id}",
                file=sys.stderr,
            )
            rotate_connector_key(connector_id, model_id, config["api_key"])
        else:
            connector_id, created = create_connector(config)
            model_id = register_model(config, connector_id)
            if args.rotate_key and not created:
                rotate_connector_key(connector_id, model_id, config["api_key"])

        deploy_model(model_id)
        print(json.dumps({"connector_id": connector_id, "model_id": model_id}, indent=2))
        return

    model_id = find_model_id(config)
    if model_id is None:
        raise SystemExit("Remote model is not registered. Run provision first.")
    print(json.dumps(predict(model_id, args.prompt), indent=2))


if __name__ == "__main__":
    main()
