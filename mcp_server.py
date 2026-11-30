from mcp.server.fastmcp import FastMCP
import rag

mcp = FastMCP("legal-tax-gst")


@mcp.tool()
def search_tax_law(question: str) -> str:
    """Search Income Tax legal documents (Income-tax Act, Income-tax Rules, circulars).
    Use this tool for direct tax, income tax, deductions, exemptions, and tax filing queries."""
    return rag.search_documents(query=question, domain="tax", n_results=3)


@mcp.tool()
def search_gst_law(question: str) -> str:
    """Search GST legal documents (GST Act, Central GST Tax Rules, Goods & Service Rates).
    Use this tool for indirect tax, GST rates, CGST/SGST/IGST rules, ITC, and GST compliance queries."""
    return rag.search_documents(query=question, domain="gst", n_results=3)


@mcp.tool()
def search_legal_documents(question: str, domain: str = "all") -> str:
    """Search across the legal knowledge base.
    Set domain to 'tax', 'gst', or 'all' (for cross-domain questions involving both Tax and GST)."""
    return rag.search_documents(query=question, domain=domain, n_results=4)


@mcp.tool()
def list_legal_sources(domain: str = "all") -> str:
    """List all indexed legal PDF documents grouped by Tax and GST domains.
    Optionally pass domain='tax', 'gst', or 'all'."""
    sources = rag.get_indexed_sources()
    normalized = domain.strip().lower()
    if normalized == "tax":
        tax_list = ", ".join(sources["tax"]) if sources["tax"] else "None"
        return f"Indexed Tax documents: {tax_list}"
    if normalized == "gst":
        gst_list = ", ".join(sources["gst"]) if sources["gst"] else "None"
        return f"Indexed GST documents: {gst_list}"
    tax_list = ", ".join(sources["tax"]) if sources["tax"] else "None"
    gst_list = ", ".join(sources["gst"]) if sources["gst"] else "None"
    return f"Indexed Tax documents: {tax_list}\nIndexed GST documents: {gst_list}"


if __name__ == "__main__":
    mcp.run(transport="stdio")
