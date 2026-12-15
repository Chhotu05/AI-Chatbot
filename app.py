
import streamlit as st

from chatbot import get_response

st.set_page_config(
    page_title="AI Chatbot",
    page_icon="🤖"
)

st.title("🤖 My AI Chatbot")

st.write(
    "Hello! I am your AI chatbot. "
    "Ask me about Python, AI and Machine Learning."
)

# Create chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Clear chat button
if st.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()

# Display old messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.write(message["content"])

# User message box
user_input = st.chat_input("Type your message here...")

if user_input:

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    response = get_response(user_input)

    st.session_state.messages.append({
        "role": "assistant",
        "content": response
    })

    with st.chat_message("assistant"):
        st.write(response)

# Sidebar
with st.sidebar:

    st.header("About")

    st.write("AI Chatbot using Python and Machine Learning.")

    st.write("Technologies used:")

    st.write("- Python")
    st.write("- NLP")
    st.write("- Scikit-learn")
    st.write("- Streamlit")
