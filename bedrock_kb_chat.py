#!/usr/bin/env python3
""" CLI chat against an AWS Bedrock Knowledge Base."""

import sys
import boto3
from botocore.exceptions import BotoCoreError, ClientError
import os

os.environ["AWS_ACCESS_KEY_ID"] = "x"
os.environ["AWS_SECRET_ACCESS_KEY"] = "xyz"
os.environ["AWS_DEFAULT_REGION"] = "us-east-1"


KNOWLEDGE_BASE_ID = "OXXXXXXXXO"
MODEL_ARN = "arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-lite-v1:0"
REGION = "us-east-1"

RETRIEVAL_CONFIG = {
    "vectorSearchConfiguration": {
        "numberOfResults": 5
    }
}

GENERATION_CONFIG = {
    "inferenceConfig": {
        "textInferenceConfig": {
            "temperature": 0,
            "maxTokens": 512,
            "stopSequences": []
        }
    },
    "guardrailConfiguration": {
        "guardrailId": "ey5mq0kzvbo7",
        "guardrailVersion": "DRAFT"
    }
}


def ask(client, question: str, session_id: str | None) -> tuple[str, str]:
    """Send a question and return (answer, session_id)."""
    params = {
        "input": {"text": question},
        "retrieveAndGenerateConfiguration": {
            "type": "KNOWLEDGE_BASE",
            "knowledgeBaseConfiguration": {
                "knowledgeBaseId": KNOWLEDGE_BASE_ID,
                "modelArn": MODEL_ARN,
                "retrievalConfiguration": RETRIEVAL_CONFIG,
                "generationConfiguration": GENERATION_CONFIG,
            }
        }
    }
    if session_id:
        params["sessionId"] = session_id

    response = client.retrieve_and_generate(**params)
    answer = response["output"]["text"]
    new_session_id = response.get("sessionId", session_id)
    return answer, new_session_id


def main():
    try:
        client = boto3.client("bedrock-agent-runtime", region_name=REGION)
    except Exception as e:
        print(f"Failed to create Bedrock client: {e}", file=sys.stderr)
        sys.exit(1)

    print("Bedrock Knowledge Base Chat")
    print("Type your question and press Enter. Type 'exit' or Ctrl-C to quit.\n")

    session_id = None
    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "bye"}:
            print("Bye!")
            break

        try:
            answer, session_id = ask(client, question, session_id)
            print(f"\nKB: {answer}\n")
        except ClientError as e:
            code = e.response["Error"]["Code"]
            msg = e.response["Error"]["Message"]
            print(f"\n[AWS Error {code}] {msg}\n", file=sys.stderr)
        except BotoCoreError as e:
            print(f"\n[BotoCore Error] {e}\n", file=sys.stderr)


if __name__ == "__main__":
    main()
