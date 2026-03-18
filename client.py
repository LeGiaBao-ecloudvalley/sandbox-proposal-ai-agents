import streamlit as st
import asyncio
import threading
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


from langchain_core.messages import HumanMessage
import json
import os
import re
import base64
from urllib.parse import unquote
import boto3
from dotenv import load_dotenv
from botocore.config import Config
from botocore import UNSIGNED
from langchain_aws import ChatBedrockConverse

# Load environment variables (including AWS Bedrock API keys) from .env
load_dotenv()

bedrock_api_token = os.environ.get('AWS_BEARER_TOKEN_BEDROCK')


def infer_region_from_bedrock_token(token: str):
    if not token or not token.startswith('bedrock-api-key-'):
        return None

    encoded = token.replace('bedrock-api-key-', '', 1)
    try:
        decoded = base64.b64decode(encoded).decode('utf-8', errors='ignore')
    except Exception:
        return None

    decoded_unquoted = unquote(decoded)

    # Try to find region inside X-Amz-Credential=.../<date>/<region>/bedrock/aws4_request
    match = re.search(r"/\d{8}/([a-z0-9-]+)/bedrock/", decoded_unquoted)
    if match:
        return match.group(1)

    return None


region = (
    os.environ.get('AWS_REGION')
    or infer_region_from_bedrock_token(bedrock_api_token)
    or 'ap-northeast-1'
)

bedrock_config = Config( 
    signature_version=UNSIGNED,
    retries={
        'max_attempts': 5,
        'mode': 'adaptive'
    },
    read_timeout=3600,
)


def _inject_auth_headers(request, **kwargs):
    # before-send fires after all signing — headers set here are final
    if bedrock_api_token and request is not None:
        request.headers['x-api-key'] = bedrock_api_token
        request.headers['Authorization'] = f"Bearer {bedrock_api_token}"
    return None  # None = proceed with the (modified) request

bedrock_runtime_client = boto3.client(
    service_name="bedrock-runtime",
    region_name=region,
    config=bedrock_config
)

# Attach auth headers for Bedrock API-key mode.
if bedrock_api_token:
    bedrock_runtime_client.meta.events.register('before-send.bedrock-runtime.*', _inject_auth_headers)

client = ChatBedrockConverse(
    client=bedrock_runtime_client,
    provider='anthropic',
    model_id='apac.anthropic.claude-3-5-sonnet-20241022-v2:0',
    region_name=region,
    temperature=0,
    max_tokens=4096,
)


def run_bedrock_invoke_smoke_test():
    payload = {
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 64,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Reply with exactly: BEDROCK_AUTH_OK"
                    }
                ]
            }
        ]
    }

    response = bedrock_runtime_client.invoke_model(
        modelId='apac.anthropic.claude-3-5-sonnet-20241022-v2:0',
        body=json.dumps(payload)
    )

    body_bytes = response['body'].read()
    body = json.loads(body_bytes)

    content_blocks = body.get('content', [])
    text_output = ""
    for block in content_blocks:
        if isinstance(block, dict) and block.get('type') == 'text':
            text_output += block.get('text', '')

    return {
        "output_text": text_output.strip(),
        "raw": body
    }

st.set_page_config(page_title="Chrome DevTools MCP Client", page_icon="🌐")
st.title("🌐 Chrome DevTools MCP Client")

# Initialize background event loop for persistent async context
@st.cache_resource
def get_background_loop():
    loop = asyncio.new_event_loop()
    def start_background_loop(loop):
        asyncio.set_event_loop(loop)
        loop.run_forever()
    thread = threading.Thread(target=start_background_loop, args=(loop,), daemon=True)
    thread.start()
    return loop

bg_loop = get_background_loop()

def run_async(coro):
    """Run an async coroutine thread-safely in the background loop."""
    return asyncio.run_coroutine_threadsafe(coro, bg_loop).result()

# Initialize session state
if 'mcp_session' not in st.session_state:
    st.session_state.mcp_session = None
if 'tools' not in st.session_state:
    st.session_state.tools = []
if 'connected' not in st.session_state:
    st.session_state.connected = False
if 'mcp_context' not in st.session_state:
    st.session_state.mcp_context = None

async def connect_to_chrome_mcp(chrome_port=9222):
    """Connect to chrome-devtools-mcp server"""
    server_params = StdioServerParameters(
        command="npx",
        args=[
            "-y",
            "chrome-devtools-mcp",
            "--no-usage-statistics"
            # The server will connect to Chrome at localhost:9222 by default
        ],
        env=None
    )
    
    try:
        # Create but don't close the context - keep connection alive
        stdio = stdio_client(server_params)
        read, write = await stdio.__aenter__()
        
        client_session = ClientSession(read, write)
        session = await client_session.__aenter__()
        
        # Initialize the connection
        await session.initialize()
        
        # List available tools
        tools_response = await session.list_tools()
        
        # Store cleanup info to keep connection alive
        return {
            'session': session,
            'tools': tools_response.tools,
            'stdio': stdio,
            'client_session': client_session,
            'read': read,
            'write': write
        }
    except Exception as e:
        st.error(f"Failed to connect: {e}")
        return None

async def call_tool(session, tool_name, arguments):
    """Call an MCP tool"""
    try:
        cleaned_args = {k: v for k, v in arguments.items() if v is not None}
        result = await session.call_tool(tool_name, arguments=cleaned_args)
        return result
    except Exception as e:
        class ErrorContent:
            type = 'text'
            text = str(e)
            def model_dump(self):
                return {'type': self.type, 'text': self.text}
                
        class ErrorResult:
            isError = True
            content = [ErrorContent()]
        return ErrorResult()

# Sidebar configuration
with st.sidebar:
    st.header("⚙️ Configuration")
    st.caption(f"Model: apac.anthropic.claude-3-5-sonnet-20241022-v2:0 | Region: {region}")
    st.caption("Auth Mode: Direct Bedrock API")
    inferred_region = infer_region_from_bedrock_token(bedrock_api_token)
    if inferred_region and os.environ.get('AWS_REGION') and inferred_region != os.environ.get('AWS_REGION'):
        st.warning(
            f"⚠️ AWS_REGION ({os.environ.get('AWS_REGION')}) does not match token region ({inferred_region})."
        )
    if bedrock_api_token:
        st.success("✅ AWS_BEARER_TOKEN_BEDROCK detected")
    else:
        st.warning("⚠️ No AWS_BEARER_TOKEN_BEDROCK found in .env")

    if st.button("🧪 Test Bedrock Auth (InvokeModel)"):
        with st.spinner("Testing Bedrock invoke_model auth..."):
            try:
                test_result = run_bedrock_invoke_smoke_test()
                st.success("✅ Bedrock invoke_model call succeeded")
                st.write(f"Model replied: {test_result['output_text']}")
            except Exception as e:
                st.error(f"❌ Bedrock invoke_model failed: {e}")
    
    chrome_port = st.number_input(
        "Chrome Debug Port",
        value=9222,
        help="Chrome must be running with --remote-debugging-port"
    )
    
    if st.button("🔌 Connect to Chrome MCP", type="primary"):
        with st.spinner("Connecting to chrome-devtools-mcp..."):
            try:
                result = run_async(connect_to_chrome_mcp(chrome_port))
                if result:
                    st.session_state.mcp_session = result['session']
                    st.session_state.tools = result['tools']
                    st.session_state.mcp_context = result
                    st.session_state.connected = True
                    st.success(f"✅ Connected! Found {len(result['tools'])} tools")
                    st.rerun()
            except Exception as e:
                st.error(f"❌ Connection failed: {e}")
    
    if st.session_state.connected:
        st.success("🟢 Connected")
        
        if st.button("🔌 Disconnect"):
            # Cleanup connection properly
            if st.session_state.mcp_context:
                try:
                    # Note: Cleanup happens when context managers are garbage collected
                    # In a production app, you'd want to properly call __aexit__ here
                    pass
                except:
                    pass
            st.session_state.connected = False
            st.session_state.mcp_session = None
            st.session_state.tools = []
            st.session_state.mcp_context = None
            st.rerun()
    else:
        st.warning("🔴 Not connected")
    
    # Show available tools
    if st.session_state.tools:
        st.divider()
        st.subheader("🛠️ Available Tools")
        for tool in st.session_state.tools:
            with st.expander(f"📌 {tool.name}"):
                st.write(tool.description)
                if hasattr(tool, 'inputSchema'):
                    st.json(tool.inputSchema)

# Main content area
if not st.session_state.connected:
    st.info("👈 Please connect to Chrome MCP using the sidebar")
    
    st.markdown("""
    ### 🚀 Getting Started
    
    1. **Start Chrome with debugging:**
       ```bash
       chrome.exe --remote-debugging-port=9222 --user-data-dir="C:\\chrome-debug-profile"
       ```
    
    2. **Install chrome-devtools-mcp:**
       ```bash
       npm install -g chrome-devtools-mcp
       ```
    
    3. **Click 'Connect to Chrome MCP'** in the sidebar
    
    ### 📚 Common Tools
    - Navigate to URLs
    - Take screenshots
    - Execute JavaScript
    - Click elements
    - Fill forms
    - Get page content
    """)
else:
    # Create tabs for different functionalities
    tab1, tab2, tab3, tab4 = st.tabs(["🌐 Browser Control", "📸 Screenshots", "🔧 Direct Tool Call", "🤖 AI Assistant"])
    
    with tab1:
        st.subheader("Browser Navigation & Control")
        
        col1, col2 = st.columns([3, 1])
        with col1:
            url = st.text_input("URL to navigate", value="https://www.example.com")
        with col2:
            if st.button("🔗 Navigate", type="primary"):
                with st.spinner(f"Navigating to {url}..."):
                    result = run_async(
                        call_tool(st.session_state.mcp_session, "navigate_page", {"url": url})
                    )
                    st.json([c.model_dump() for c in result.content] if hasattr(result, 'content') else str(result))
        
        col1, col2, col3 = st.columns(3)
        with col1:
            if st.button("⬅️ Back"):
                result = run_async(
                    call_tool(st.session_state.mcp_session, "navigate_page", {"type": "back"})
                )
                st.json([c.model_dump() for c in result.content] if hasattr(result, 'content') else str(result))
        with col2:
            if st.button("➡️ Forward"):
                result = run_async(
                    call_tool(st.session_state.mcp_session, "navigate_page", {"type": "forward"})
                )
                st.json([c.model_dump() for c in result.content] if hasattr(result, 'content') else str(result))
        with col3:
            if st.button("🔄 Reload"):
                result = run_async(
                    call_tool(st.session_state.mcp_session, "navigate_page", {"type": "reload"})
                )
                st.json([c.model_dump() for c in result.content] if hasattr(result, 'content') else str(result))
    
    with tab2:
        st.subheader("Take Screenshot")
        
        if st.button("📸 Capture Screenshot"):
            with st.spinner("Taking screenshot..."):
                result = run_async(
                    call_tool(st.session_state.mcp_session, "take_screenshot", {"format": "png"})
                )
                if result and not getattr(result, "isError", False):
                    st.success("Screenshot taken!")
                    st.json([c.model_dump() for c in result.content] if hasattr(result, 'content') else str(result))
                else:
                    st.error(getattr(result, "content", "Unknown error"))
    
    with tab3:
        st.subheader("Direct Tool Call")
        
        # Tool selector
        tool_names = [tool.name for tool in st.session_state.tools]
        selected_tool = st.selectbox("Select Tool", tool_names)
        
        # Show tool details
        tool_info = next((t for t in st.session_state.tools if t.name == selected_tool), None)
        if tool_info:
            st.write(f"**Description:** {tool_info.description}")
            
            # Arguments input
            st.write("**Arguments (JSON):**")
            arguments_json = st.text_area(
                "Tool Arguments",
                value="{}",
                height=150,
                help="Enter arguments as JSON"
            )
            
            if st.button("🚀 Execute Tool"):
                try:
                    arguments = json.loads(arguments_json)
                    with st.spinner(f"Calling {selected_tool}..."):
                        result = run_async(
                            call_tool(st.session_state.mcp_session, selected_tool, arguments)
                        )
                        st.success("Tool executed!")
                        if hasattr(result, "isError") and result.isError:
                            st.error(getattr(result, "content", "Unknown error"))
                        else:
                            st.json([c.model_dump() for c in result.content] if hasattr(result, 'content') else str(result))
                except json.JSONDecodeError:
                    st.error("Invalid JSON in arguments")
                except Exception as e:
                    st.error(f"Error: {e}")

        with tab4:
            st.subheader("AI-Powered Browser Control")
            
            if 'chat_history' not in st.session_state:
                st.session_state.chat_history = []
            
            # Display chat history
            for msg in st.session_state.chat_history:
                if msg.type == "human":
                    with st.chat_message("user"):
                        st.write(msg.content)
                elif msg.type == "ai":
                    with st.chat_message("assistant"):
                        if isinstance(msg.content, str):
                            st.write(msg.content)
                        elif isinstance(msg.content, list):
                            for block in msg.content:
                                if isinstance(block, dict) and block.get("type") == "text":
                                    st.write(block["text"])
                                elif isinstance(block, dict) and block.get("type") == "tool_use":
                                    st.write(f"🛠️ Tool Use: `{block['name']}`")
                                    with st.expander("Tool Input"):
                                        st.json(block["input"])
                elif msg.type == "tool":
                    with st.chat_message("tool", avatar="🛠️"):
                        st.write(f"Result for `{msg.name}`:")
                        if str(msg.content).startswith("{") or str(msg.content).startswith("["):
                            try:
                                st.json(json.loads(str(msg.content)))
                            except:
                                st.write(msg.content)
                        else:
                            st.write(msg.content)
            
            user_prompt = st.chat_input("Tell the AI what to do with the browser...")

            if user_prompt:
                from langchain_core.messages import HumanMessage, AIMessage, ToolMessage, SystemMessage

                user_msg = HumanMessage(content=user_prompt)
                st.session_state.chat_history.append(user_msg)
                
                with st.chat_message("user"):
                    st.write(user_prompt)
                
                # Convert MCP tools to standard Langchain function calling format
                claude_tools = []
                for tool in st.session_state.tools:
                    claude_tools.append({
                        "type": "function",
                        "function": {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.inputSchema
                        }
                    })
                
                with st.spinner("Thinking..."):
                    llm_with_tools = client.bind_tools(claude_tools)

                    system_msg = SystemMessage(content=(
                        "You are a browser automation agent with full control of a live Chrome browser "
                        "via Chrome DevTools MCP tools. "
                        "When the user asks about anything on a webpage — pricing, elements, content, forms — "
                        "you MUST use your tools to navigate there and interact with it directly. "
                        "Never answer from memory. Always navigate, inspect, click, fill, and screenshot as needed. "
                        "For multi-step tasks: navigate first, take a screenshot to see the page, "
                        "then interact with elements step by step. "
                        "Use get_page_content or execute_javascript to read page data when needed."
                    ))

                    # Agentic loop
                    max_iterations = 10
                    iterations = 0

                    while iterations < max_iterations:
                        iterations += 1
                        try:
                            response = llm_with_tools.invoke([system_msg] + st.session_state.chat_history)
                        except Exception as e:
                            error_text = str(e)
                            if "AccessDeniedException" in error_text and "API Key" in error_text:
                                st.error(
                                    "Bedrock authentication failed. "
                                    "Refresh AWS_BEARER_TOKEN_BEDROCK in .env, ensure region matches token region, "
                                    "and restart Streamlit."
                                )
                            else:
                                st.error(f"LLM invocation error: {error_text}")
                            break

                        st.session_state.chat_history.append(response)
                        
                        with st.chat_message("assistant"):
                            if isinstance(response.content, str) and response.content:
                                st.write(response.content)
                            elif isinstance(response.content, list):
                                for block in response.content:
                                    if isinstance(block, dict) and block.get("type") == "text":
                                        st.write(block["text"])
                                    elif isinstance(block, dict) and block.get("type") == "tool_use":
                                        st.write(f"🛠️ Tool Use: `{block.get('name')}`")
                        
                        if not response.tool_calls:
                            break
                            
                        # Handle tool calls
                        for tool_call in response.tool_calls:
                            tool_name = tool_call["name"]
                            tool_args = tool_call["args"]
                            tool_id = tool_call["id"]
                            
                            with st.status(f"🛠️ Executing `{tool_name}`...", expanded=True) as status:
                                st.write("Arguments:")
                                st.json(tool_args)
                                
                                result = run_async(
                                    call_tool(
                                        st.session_state.mcp_session,
                                        tool_name,
                                        tool_args
                                    )
                                )
                                
                                if hasattr(result, "isError") and result.isError:
                                    content_str = str(getattr(result, "content", "Unknown error"))
                                    status.update(label=f"❌ Error in `{tool_name}`", state="error")
                                else:
                                    try:
                                        content_list = [c.model_dump() for c in result.content] if hasattr(result, 'content') else []
                                        content_str = json.dumps(content_list)
                                    except Exception as e:
                                        content_str = str(getattr(result, "content", result))
                                    status.update(label=f"✅ Finished `{tool_name}`", state="complete")
                                
                                st.write("Result:")
                                st.write(content_str)
                                
                                tool_msg = ToolMessage(
                                    content=content_str,
                                    name=tool_name,
                                    tool_call_id=tool_id
                                )
                                st.session_state.chat_history.append(tool_msg)
                        
                        # Loop continues to next iteration so model can observe tool results