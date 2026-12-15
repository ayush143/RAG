from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from  langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

loader=PyPDFLoader("data/Ayush_Kumar_Singh_Resume.pdf")
load_dotenv()

document=loader.load()

Text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks=Text_splitter.split_documents(document)

embeddings= HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5" )

vector_store=QdrantVectorStore.from_documents(
             documents=chunks,
             embedding=embeddings,
             location=":memory:",
             collection_name="basic_rag"

) 
# in upper part we created embedding of my pdf now we will move toward data retrival part

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k":3}
)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0.2
)

prompt = ChatPromptTemplate.from_messages([
   ("system", "Answer strictly using the provided context.\n\nContext:\n{context}"),
    ("human",   "{question}")
])

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

rag_chain = {
        "context": retriever | format_docs,
        "question": RunnablePassthrough(),
    } | prompt | llm | StrOutputParser()


response = rag_chain.invoke("What projects and technical skills are listed in the resume?")
print(response)