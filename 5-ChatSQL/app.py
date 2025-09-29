import streamlit as st
from pathlib import Path
from sqlalchemy import create_engine
import sqlite3
from sqlalchemy.pool import StaticPool
import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.sql_database import SQLDatabase
from langchain.agents import create_sql_agent
from langchain.agents.agent_types import AgentType
from langchain.callbacks import StreamlitCallbackHandler
from langchain.agents.agent_toolkits import SQLDatabaseToolkit

# Load environment variables
load_dotenv()

# Streamlit page settings
st.set_page_config(page_title="LangChain: Chat with SQL DB", page_icon="🦜")
st.title("🦜 LangChain: Chat with SQL DB")

# DB type selection
LOCALDB = "local"
MYSQL = "mysql"
radio_opt = ["Use SQLite3 Database - student.db", "Connect to your MySQL Database"]
selected_opt = st.sidebar.radio("Choose the DB to chat with:", radio_opt)

# Select DB type
db_uri = MYSQL if radio_opt.index(selected_opt) == 1 else LOCALDB

# MySQL fields
mysql_host = mysql_user = mysql_password = mysql_db = None
if db_uri == MYSQL:
    mysql_host = st.sidebar.text_input("MySQL Host")
    mysql_user = st.sidebar.text_input("MySQL User")
    mysql_password = st.sidebar.text_input("MySQL Password", type="password")
    mysql_db = st.sidebar.text_input("MySQL Database")

# Groq API Key
api_key = st.sidebar.text_input("Groq API Key", type="password", value=os.getenv("GROQ_API_KEY", ""))

# Validate inputs
if not api_key:
    st.warning("Please enter your Groq API Key.")
    st.stop()

if db_uri == MYSQL and not all([mysql_host, mysql_user, mysql_password, mysql_db]):
    st.warning("Please provide all MySQL connection details.")
    st.stop()

# LLM
llm = ChatGroq(groq_api_key=api_key, model_name="Llama3-8b-8192", streaming=True)

# DB Config function
@st.cache_resource(ttl="2h")
def configure_db(db_uri, mysql_host=None, mysql_user=None, mysql_password=None, mysql_db=None):
    if db_uri == LOCALDB:
        dbfilepath = (Path.cwd() / "student.db").resolve()
        if not dbfilepath.exists():
            st.error(f"Database file not found at {dbfilepath}")
            st.stop()

        creator = lambda: sqlite3.connect(f"file:{dbfilepath}?mode=ro", uri=True)
        return SQLDatabase(
            create_engine(
                "sqlite://",
                creator=creator,
                poolclass=StaticPool,
                connect_args={"check_same_thread": False}
            )
        )
    else:
        engine_url = f"mysql+mysqlconnector://{mysql_user}:{mysql_password}@{mysql_host}/{mysql_db}"
        return SQLDatabase(create_engine(engine_url))

# Configure DB
db = configure_db(db_uri, mysql_host, mysql_user, mysql_password, mysql_db)

# LangChain Toolkit and Agent
toolkit = SQLDatabaseToolkit(db=db, llm=llm)
agent = create_sql_agent(
    llm=llm,
    toolkit=toolkit,
    verbose=True,
    agent_type=AgentType.ZERO_SHOT_REACT_DESCRIPTION
)

# Chat session init
if "messages" not in st.session_state or st.sidebar.button("Clear message history"):
    st.session_state.messages = [{"role": "assistant", "content": "How can I help you?"}]

# Display previous messages
for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# Chat input
user_query = st.chat_input("Ask anything from the database")
if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    st.chat_message("user").write(user_query)

    with st.chat_message("assistant"):
        streamlit_callback = StreamlitCallbackHandler(st.container())
        try:
            response = agent.run(user_query, callbacks=[streamlit_callback])
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.write(response)
        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            st.session_state.messages.append({"role": "assistant", "content": error_msg})
            st.error(error_msg)
