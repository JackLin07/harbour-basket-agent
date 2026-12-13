"""MCP server over the same shopping tools the agent calls.

Uses the official MCP Python SDK v2 (`mcp.server.MCPServer`). A v1 tutorial
would use `mcp.server.fastmcp.FastMCP`; that module still exists, but new
code should follow the v2 server. Docs: https://py.sdk.modelcontextprotocol.io/

Install: pip install 'harbour-basket-agent[mcp]'

The server does not read secrets. The default customer id comes from settings,
and each tool also accepts customer_id so a host can pass the signed-in customer.
"""

from __future__ import annotations

import json
from typing import Any

from shopping_agent.backend import ShoppingService
from shopping_agent.config import get_settings


def _loads(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {"ok": False, "error": "internal_error", "message": raw}


def build_server(service: ShoppingService | None = None):
    """Construct an MCP server with the shopping tools registered."""
    try:
        from mcp.server import MCPServer
    except ImportError as exc:
        raise ImportError("The MCP SDK is not installed. pip install 'harbour-basket-agent[mcp]'.") from exc

    shopping = service or ShoppingService.default()
    default_customer = get_settings().default_customer_id
    server = MCPServer(
        "harbour-basket",
        instructions=(
            "Tools for the fictional Harbour Basket supermarket. "
            "Catalogue, prices, and policies are synthetic. Do not invent them."
        ),
    )

    def _customer(customer_id: str | None) -> str:
        return customer_id or default_customer

    @server.tool(description="Search the Harbour Basket catalogue by keywords and filters.")
    def search_products(
        query: str = "",
        category: str | None = None,
        dietary_tags: list[str] | None = None,
        allergen_free: list[str] | None = None,
        max_price: float | None = None,
        limit: int = 8,
    ) -> dict[str, Any]:
        from shopping_agent.agent.tools import execute_tool

        return _loads(
            execute_tool(
                "search_products",
                {
                    "query": query,
                    "category": category,
                    "dietary_tags": dietary_tags,
                    "allergen_free": allergen_free,
                    "max_price": max_price,
                    "limit": limit,
                },
                service=shopping,
                customer_id=default_customer,
            )
        )

    @server.tool(description="Add a product id to a customer's cart.")
    def add_to_cart(product_id: str, quantity: int = 1, customer_id: str | None = None) -> dict[str, Any]:
        from shopping_agent.agent.tools import execute_tool

        return _loads(
            execute_tool(
                "add_to_cart",
                {"product_id": product_id, "quantity": quantity},
                service=shopping,
                customer_id=_customer(customer_id),
            )
        )

    @server.tool(description="Show a customer's current cart.")
    def view_cart(customer_id: str | None = None) -> dict[str, Any]:
        from shopping_agent.agent.tools import execute_tool

        return _loads(execute_tool("view_cart", {}, service=shopping, customer_id=_customer(customer_id)))

    @server.tool(description="Look up one order, or list recent orders when order_id is omitted.")
    def check_order(order_id: str | None = None, customer_id: str | None = None) -> dict[str, Any]:
        from shopping_agent.agent.tools import execute_tool

        arguments: dict[str, Any] = {}
        if order_id:
            arguments["order_id"] = order_id
        return _loads(execute_tool("check_order", arguments, service=shopping, customer_id=_customer(customer_id)))

    @server.tool(description="Log a missing-item, damage, or refund issue. Does not issue the refund itself.")
    def report_issue(
        description: str,
        order_id: str | None = None,
        issue_type: str = "other",
        product_ids: list[str] | None = None,
        customer_id: str | None = None,
    ) -> dict[str, Any]:
        from shopping_agent.agent.tools import execute_tool

        return _loads(
            execute_tool(
                "report_issue",
                {
                    "description": description,
                    "order_id": order_id,
                    "issue_type": issue_type,
                    "product_ids": product_ids,
                },
                service=shopping,
                customer_id=_customer(customer_id),
            )
        )

    @server.tool(description="Retrieve policy sections or product blurbs for a semantic question.")
    def retrieve_knowledge(query: str, top_k: int = 5, source: str | None = None) -> dict[str, Any]:
        from shopping_agent.agent.tools import execute_tool

        return _loads(
            execute_tool(
                "retrieve_knowledge",
                {"query": query, "top_k": top_k, "source": source},
                service=shopping,
                customer_id=default_customer,
            )
        )

    return server


def main() -> None:
    """CLI entry point used by `make mcp` and the harbour-basket-mcp script."""
    server = build_server()
    server.run()


if __name__ == "__main__":
    main()
