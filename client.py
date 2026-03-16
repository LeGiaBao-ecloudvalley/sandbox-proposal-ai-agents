import streamlit as st
import asyncio
import threading
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


from langchain_core.messages import HumanMessage
import json
import ast
import os
import boto3
from botocore.config import Config
from langchain_aws import ChatBedrockConverse

region = os.environ.get('AWS_REGION', 'us-west-2') or None
helicone_bedrock_endpoint = f"https://bedrock.helicone.ai/v1/{region}"

bedrock_config = Config( 
    retries={
        'max_attempts': 5,
        'mode': 'adaptive'
    },
    read_timeout=3600,
)

bedrock_runtime_client = boto3.client(
    service_name="bedrock-runtime",
    region_name=region,
    endpoint_url=helicone_bedrock_endpoint,
    config=bedrock_config
)

client = ChatBedrockConverse(
    bedrock_client=bedrock_runtime_client,
    provider='anthropic',
    model_id='anthropic.claude-3-5-sonnet-20241022-v2:0',
    region_name=region,
    temperature=0,
    max_tokens=4096,
    config=bedrock_config
)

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
    tab1, tab2, tab_inspect, tab3, tab4 = st.tabs(["🌐 Browser Control", "📸 Screenshots", "🔍 DOM Inspector", "🔧 Direct Tool Call", "🤖 AI Assistant"])
    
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

    with tab_inspect:
        st.subheader("DOM Inspector")
        st.markdown("Extract and view interactive elements from the current page.")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("🔍 Get Interactive Elements", use_container_width=True):
                with st.spinner("Scanning page..."):
                    js_query = "() => { return Array.from(document.querySelectorAll('button, a, input, select, textarea')).filter(el => el.getBoundingClientRect().width > 0).map((el, i) => ({ index: i, tag: el.tagName.toLowerCase(), text: (el.innerText || el.value || el.placeholder || el.ariaLabel || '').trim().substring(0, 50), id: el.id, className: el.className })).filter(el => el.text !== ''); }"

                    result = run_async(
                        call_tool(st.session_state.mcp_session, "evaluate_script", {"function": js_query})
                    )

                    if getattr(result, "isError", False):
                        st.error(getattr(result, "content", "Failed to extract elements"))
                    else:
                        content_list = result.content if hasattr(result, "content") else []
                        parsed = False
                        for entry in content_list:
                            if getattr(entry, "type", None) == "text":
                                try:
                                    raw_text = (entry.text or "").strip()
                                    if "Script ran on page and returned:" in raw_text:
                                        raw_text = raw_text.split("Script ran on page and returned:", 1)[1].strip()

                                    while raw_text.startswith('"') and raw_text.endswith('"') and len(raw_text) > 1:
                                        raw_text = raw_text[1:-1].replace('\\"', '"').replace('\\n', '\n').strip()

                                    start_idx = raw_text.find("[")
                                    end_idx = raw_text.rfind("]")
                                    if start_idx == -1 or end_idx == -1 or end_idx < start_idx:
                                        continue

                                    json_str = raw_text[start_idx:end_idx + 1]
                                    try:
                                        elements = json.loads(json_str)
                                    except json.JSONDecodeError:
                                        elements = ast.literal_eval(json_str)

                                    if elements:
                                        st.success("Extracted interactive elements")
                                        st.dataframe(elements, use_container_width=True)
                                    else:
                                        st.info("No interactive elements found.")
                                    parsed = True
                                    break
                                except Exception:
                                    continue

                        if not parsed:
                            st.error("Could not parse interactive elements from tool output.")

        with col2:
            if st.button("📄 Get Full HTML", use_container_width=True):
                with st.spinner("Extracting HTML..."):
                    js_query = "() => document.documentElement.outerHTML"

                    result = run_async(
                        call_tool(st.session_state.mcp_session, "evaluate_script", {"function": js_query})
                    )

                    if getattr(result, "isError", False):
                        st.error(getattr(result, "content", "Failed to get HTML"))
                    else:
                        st.success("HTML extracted")
                        content_list = result.content if hasattr(result, "content") else []
                        rendered = False
                        for entry in content_list:
                            if getattr(entry, "type", None) == "text":
                                with st.expander("View Raw HTML", expanded=True):
                                    st.text_area("HTML Output", entry.text or "", height=400)
                                rendered = True
                                break

                        if not rendered:
                            st.error("No HTML output was returned by the tool.")
    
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
            
            user_prompt = st.chat_input("Tell the AI what to do with the browser...")
            
            if user_prompt:
                # Convert MCP tools to Claude format
                claude_tools = []
                for tool in st.session_state.tools:
                    claude_tools.append({
                        "name": tool.name,
                        "description": tool.description,
                        "input_schema": tool.inputSchema
                    })
                
                # Call Claude with tools
                response = client.invoke(
                    [HumanMessage(content=user_prompt)],
                    tools=claude_tools
                )
                
                # Handle tool calls
                if response.stop_reason == "tool_use":
                    for block in response.content:
                        if block.type == "tool_use":
                            # AI decided to call a tool
                            result = run_async(
                                call_tool(
                                    st.session_state.mcp_session,
                                    block.name,
                                    block.input
                                )
                            )
                            st.write(f"🤖 Called: {block.name}")
                            
                            if hasattr(result, "isError") and result.isError:
                                st.error(getattr(result, "content", "Unknown error"))
                            else:
                                st.json([c.model_dump() for c in result.content] if hasattr(result, 'content') else str(result))