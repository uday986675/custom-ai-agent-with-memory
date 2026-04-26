# src/main.py - Updated version without audio
import streamlit as st
import tempfile
from pathlib import Path
from src.agent_rest import CustomAgent  # Using REST agent
from src.config import Config
import time

# Page configuration
st.set_page_config(
    page_title="AI Agent with Long-Term Memory",
    page_icon="🧠",
    layout="wide"
)

# Initialize session state
if "session_id" not in st.session_state:
    st.session_state.session_id = f"session_{int(time.time())}"
if "messages" not in st.session_state:
    st.session_state.messages = []
if "agent" not in st.session_state:
    st.session_state.agent = CustomAgent()
if "memory_mode" not in st.session_state:
    st.session_state.memory_mode = "both"  # options: short, both

# Sidebar
with st.sidebar:
    st.title("🧠 Memory Settings")
    
    st.markdown("---")
    st.subheader("Memory Configuration")
    
    memory_mode = st.selectbox(
        "Memory Mode",
        options=["both", "short-term only"],
        format_func=lambda x: {
            "both": "Full Memory (Short + Long Term)",
            "short-term only": "Short-Term Only"
        }.get(x, x),
        key="memory_mode_select"
    )
    st.session_state.memory_mode = memory_mode
    
    st.markdown("---")
    st.subheader("Memory Stats")
    
    if st.button("Refresh Stats"):
        stats = st.session_state.agent.get_memory_stats(st.session_state.session_id)
        st.info(f"""
        📊 **Current Session**
        - Short-term messages: {stats['short_term_messages']}
        - Long-term memories: {stats['long_term_memories']}
        - Session active: {stats['session_active']}
        """)
    
    if st.button("Clear Conversation Memory"):
        st.session_state.agent.clear_memory(st.session_state.session_id)
        st.session_state.messages = []
        st.rerun()
    
    st.markdown("---")
    st.markdown("""
    ### How Memory Works
    
    **Short-Term Memory** (Redis)
    - Stores last 10 conversations
    - Sliding window
    - Fast retrieval
    
    **Long-Term Memory** (ChromaDB)
    - Semantic search
    - Stores important facts
    - Vector similarity retrieval
    """)

# Main chat interface
st.title("💬 AI Agent with Long-Term Memory")
st.caption("I remember our conversations and learn from them!")

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "timestamp" in message:
            st.caption(f"🕐 {message['timestamp']}")

# Chat input area
user_input = st.chat_input("Type your message here...")

if user_input:
    # Add user message to display
    st.session_state.messages.append({
        "role": "user",
        "content": user_input,
        "timestamp": time.strftime("%H:%M:%S")
    })
    
    with st.chat_message("user"):
        st.markdown(user_input)
    
    # Process with agent
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        
        # Determine if we should store in long-term memory
        store_in_memory = (st.session_state.memory_mode == "both")
        
        # Get response
        response = st.session_state.agent.process_message(
            st.session_state.session_id,
            user_input,
            store_in_memory=store_in_memory
        )
        
        response_placeholder.markdown(response)
        
        # Add assistant message to display
        st.session_state.messages.append({
            "role": "assistant",
            "content": response,
            "timestamp": time.strftime("%H:%M:%S")
        })

# Footer
st.markdown("---")
st.caption("""
**Note:** The agent stores important information (preferences, facts, personal details) 
in long-term memory. This enables personalized conversations across sessions!
""")