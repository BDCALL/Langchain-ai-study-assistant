# ================================
# 1. LOAD DOCUMENT
# ================================
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("data/notes.pdf")
documents = loader.load()

# ================================
# 2. SPLIT DOCUMENT
# ================================
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)

docs = splitter.split_documents(documents)

# ================================
# 3. EMBEDDINGS + VECTOR STORE
# ================================
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS

embeddings = OpenAIEmbeddings()
db = FAISS.from_documents(docs, embeddings)

retriever = db.as_retriever()

# ================================
# 4. LLM
# ================================
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(model="gpt-4.1-mini")

# ================================
# 5. PROMPT TEMPLATE
# ================================
from langchain_core.prompts import PromptTemplate

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
Use the context below to answer the question clearly.

Context:
{context}

Question:
{question}
"""
)

# ================================
# 6. RAG CHAIN
# ================================
from langchain.chains import RetrievalQA

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type_kwargs={"prompt": prompt}
)

# ================================
# 7. MEMORY
# ================================
from langchain.memory import ConversationBufferMemory

memory = ConversationBufferMemory(
    memory_key="chat_history",
    return_messages=True
)

# ================================
# 8. TOOLS
# ================================
from langchain.tools import Tool

def calculator(x):
    return str(eval(x))

tools = [
    Tool(
        name="Calculator",
        func=calculator,
        description="Use this for math calculations"
    ),
    Tool(
        name="Document QA",
        func=qa_chain.run,  # still fine inside tool
        description="Use this to answer questions from the PDF"
    )
]

# ================================
# 9. AGENT
# ================================
from langchain.agents import initialize_agent

agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="chat-conversational-react-description",
    memory=memory,
    verbose=True
)

# ================================
# 10. RUN LOOP
# ================================
print("AI Study Assistant Ready 🚀")

while True:
    query = input("\nAsk: ")

    if query.lower() == "exit":
        break

    response = agent.invoke({"input": query})
    print("\nAnswer:", response["output"])