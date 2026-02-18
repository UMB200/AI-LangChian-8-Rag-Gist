import os
from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_pinecone import PineconeVectorStore
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from operator import itemgetter
load_dotenv()

print("Initializing RAG..........")
embeddings = OpenAIEmbeddings()
vector_store = PineconeVectorStore(index_name=os.getenv("INDEX_NAME"), embedding=embeddings)
llm = ChatOpenAI()
retriever = vector_store.as_retriever(search_kwargs={"k": 3})
prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    {context}
    Question: {question}
    Provide a detailed answer:""")

def format_docs(docs):
    """Format the documents to a string"""
    return "\n\n".join(doc.page_content for doc in docs)

# ============================================================================
# IMPLEMENTATION 1: Without LCEL (Simple Function-Based Approach)
# ============================================================================
def retrieval_chain_without_lcel(query: str):
    """
    Simple retrieval chain without LCEL.
    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - Harder to compose with other chains
    - More verbose and error-prone
    """
    # Step 1: Retrieve relevant documents
    docs = retriever.invoke(query)
    # Step 2: Format the documents into a context string
    formatted_docs = format_docs(docs)
    # Step 3: Format the prompt with context and question
    messages = prompt_template.format_messages(context=formatted_docs, question=query)
    # Step 4: Invoke LLM with the formatted messages
    response = llm.invoke(messages)
    # Step 5: Return the content
    return response.content

# ============================================================================
# IMPLEMENTATION 2: With LCEL (LangChain Expression Language) - BETTER APPROACH
# ============================================================================
def create_retrieval_chain_with_lcl():
    """
     Create a retrieval chain using LCEL (LangChain Expression Language).
    Returns a chain that can be invoked with {"question": "..."}

    Advantages over non-LCEL approach:
    - Declarative and composable: Easy to chain operations with pipe operator (|)
    - Built-in streaming: chain.stream() works out of the box
    - Built-in async: chain.ainvoke() and chain.astream() available
    - Batch processing: chain.batch() for multiple inputs
    - Type safety: Better integration with LangChain's type system
    - Less code: More concise and readable
    - Reusable: Chain can be saved, shared, and composed with other chains
    - Better debugging: LangChain provides better observability tools
    """
    retrieval_chain = (RunnablePassthrough.assign(context=itemgetter("question")| retriever | format_docs)
    | prompt_template | llm | StrOutputParser())
    return retrieval_chain

def output_result(option_to_implement, implementation_type: str, query: str):
    print("\n" + "=" * 70)
    print(implementation_type)
    print("=" * 70)
    result = option_to_implement(query)
    print("\nAnswer:")
    print(result)

if __name__ == "__main__":
    print("Starting RAG..........")
    # Query
    query = "what is Pinecone in machine learning?"

    # ========================================================================
    # Option 0: Raw invocation without RAG
    # ========================================================================
    output_result(lambda q:llm.invoke([HumanMessage(content=q)]).content, "IMPLEMENTATION 0:Raw LLM Invocation (No RAG)", query)

    # ========================================================================
    # Option 1: Use implementation WITHOUT LCEL
    # ========================================================================
    output_result(retrieval_chain_without_lcel, "IMPLEMENTATION 1: Without LCEL", query)

    # ========================================================================
    # Option 2: Use implementation WITH LCEL (Better Approach)
    # ========================================================================
    output_result(lambda q: create_retrieval_chain_with_lcl().invoke({"question": q}), "IMPLEMENTATION 2: With LCEL - Better Approach", query)