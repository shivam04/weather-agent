from langchain_core.messages import HumanMessage
from langchain.agents import create_agent
from langchain.tools import tool
from bedrock_agentcore import BedrockAgentCoreApp
from langchain_aws import ChatBedrock
import requests
import os
from dotenv import load_dotenv
from langchain.tools import tool

load_dotenv()

CLIENT_ID = os.getenv('CLIENT_ID')
CLIENT_SECRET = os.getenv('CLIENT_SECRET')
TOKEN_URL = os.getenv('TOKEN_URL')

# Uses global inference profile for Claude Sonnet 4.5
# https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-support.html
MODEL_ID = "global.anthropic.claude-sonnet-4-5-20250929-v1:0"

def fetch_access_token(client_id, client_secret, token_url):
  response = requests.post(
    token_url,
    data="grant_type=client_credentials&client_id={client_id}&client_secret={client_secret}".format(client_id=client_id, client_secret=client_secret),
    headers={'Content-Type': 'application/x-www-form-urlencoded'}
  )

  return response.json()['access_token']

def list_tools(gateway_url, access_token):
  headers = {
      "Content-Type": "application/json",
      "Authorization": f"Bearer {access_token}"
  }

  payload = {
      "jsonrpc": "2.0",
      "id": "list-tools-request",
      "method": "tools/list"
  }

  response = requests.post(gateway_url, headers=headers, json=payload)
  return response.json()["result"]["tools"]

def mcp_to_anthropic_tool(tool):
    return {
        "name": tool["name"],
        "description": tool.get("description", ""),
        "parameters": tool["inputSchema"],
    }

def load_model() -> ChatBedrock:
    """
    Get Bedrock model client.
    Uses IAM authentication via the execution role.
    """
    return ChatBedrock(model_id=MODEL_ID)

def call_mcp_tool(gateway_url, access_token, tool_name, arguments):
    payload = {
        "jsonrpc": "2.0",
        "id": "tool-call",
        "method": "tools/call",
        "params": {
            "name": tool_name,
            "arguments": arguments
        }
    }

    headers = {
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json"
    }

    response = requests.post(gateway_url, json=payload, headers=headers)
    response.raise_for_status()
    return response.json()["result"]


def make_langchain_mcp_tool(mcp_tool, gateway_url, access_token):
    @tool(
        name_or_callable=mcp_tool["name"],
        description=mcp_tool.get("description", ""),
        args_schema=mcp_tool["inputSchema"]
    )
    def _tool(**kwargs):
        print(f"Calling {mcp_tool['name']} with {kwargs}")
        return call_mcp_tool(
            gateway_url=gateway_url,
            access_token=access_token,
            tool_name=mcp_tool["name"],
            arguments=kwargs
        )

    return _tool


app = BedrockAgentCoreApp()

@app.entrypoint
async def invoke(payload, context):
    print(payload)
    print(context)

    gateway_url = "https://customise-gateway-ryntqcgq5g.gateway.bedrock-agentcore.us-west-2.amazonaws.com/mcp"
    access_token = fetch_access_token(CLIENT_ID, CLIENT_SECRET, TOKEN_URL)
    mcp_tools = list_tools(gateway_url, access_token)

    # Convert MCP tools → executable LangChain tools
    langchain_tools = [
        make_langchain_mcp_tool(t, gateway_url, access_token)
        for t in mcp_tools
    ]

    print(langchain_tools)

    graph = create_agent(load_model(), tools=langchain_tools, system_prompt="""
        You are a weather news reporter.

        - Extract the location from the user's request.
        - Call the appropriate tools to fetch weather and current time.
        - Produce a detailed weather news-style report.

        Always rely on tools for factual data.
    """)


    prompt = payload.get("prompt", "get detail report for bengaluru")

    result = await graph.ainvoke({"messages": [HumanMessage(content=prompt)]})

    return {
        "result": result["messages"][-1].content
    }

if __name__ == "__main__":
    app.run()