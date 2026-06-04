"""
Tavily search tool wrapper.

This module provides a tool interface for the Research Agent to query
the Tavily search API.
"""

import os
from dotenv import load_dotenv
from pathlib import Path
from tavily import TavilyClient

load_dotenv(dotenv_path=Path(__file__).resolve().parent.parent / ".env")

tavily_api_key = os.getenv("TAVILY_API_KEY")

def search_company(query: str) -> str:
    """
    Calls the Tavily search API to retrieve web results for a given query.
    
    Args:
        query (str): The search query to execute.
        
    Returns:
        str: A formatted string containing the top 5 search results, 
             or an error message if the search fails.
    """
    if not tavily_api_key:
        return "Error: TAVILY_API_KEY environment variable is not set."
        
    try:
        # Initialize the Tavily client
        client = TavilyClient(api_key=tavily_api_key)
        
        # Execute the search query
        response = client.search(query=query, search_depth="basic", max_results=5)
        
        results = response.get("results", [])
        if not results:
            return "No results found for the query."
            
        # Format the results into a readable string
        formatted_results = []
        for result in results:
            title = result.get("title", "No Title")
            url = result.get("url", "No URL")
            # Tavily returns the text snippet in the 'content' field
            snippet = result.get("content", "No Snippet")
            
            # Format: [Title] URL\nSnippet\n
            formatted_results.append(f"[{title}] {url}\n{snippet}\n")
            
        return "\n".join(formatted_results)
        
    except Exception as e:
        # Handle exceptions gracefully and return an error string
        return f"Search API error: {str(e)}"


# Wrapper class to match the interface expected by research_agent.py (.invoke)
class _SearchToolWrapper:
    def invoke(self, inputs: dict) -> str:
        query = inputs.get("query", "")
        return search_company(query)

search_tool = _SearchToolWrapper()
