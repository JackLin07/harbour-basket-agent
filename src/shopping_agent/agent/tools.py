"""Tool schemas and dispatch.

Tools talk to ShoppingService, not to the JSON files. The model never chooses
the customer id: the agent loop passes the signed-in customer, and any
customer id in the model arguments is dropped.
"""

from __future__ import annotations

import json
from typing import Any

from shopping_agent.backend import ShoppingService
from shopping_agent.backend.service import error_payload
from shopping_agent.rag.embeddings import build_embedder
from shopping_agent.rag.retriever import InMemoryRetriever

_ISSUE_TYPES: set[str] = {
    "missing_item",
    "damaged",
    "wrong_item",
    "quality",
    "late_delivery",
    "refund_request",
    "other",
}

_retrievers: dict[int, InMemoryRetriever] = {}


def _function_tool(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def _string_array(description: str) -> dict[str, Any]:
    return {"type": "array", "items": {"type": "string"}, "description": description}


TOOL_SCHEMAS: list[dict[str, Any]] = [
    _function_tool(
        "search_products",
        "Search the Harbour Basket catalogue. Use this for product requests, "
        "including dietary tags, allergens, and price limits. Do not invent products. "
        "If a stock question returns nothing, call again with in_stock_only false. "
        "Do not treat lactose-free dairy as dairy-free.",
        {
            "query": {"type": "string", "description": "Keywords, such as 'ripe avocado' or 'oat milk'."},
            "category": {"type": "string", "description": "Optional category name."},
            "subcategory": {"type": "string", "description": "Optional subcategory name."},
            "dietary_tags": _string_array("Required dietary tags, e.g. vegan, gluten-free, halal."),
            "allergen_free": _string_array("Allergens to exclude, e.g. peanuts, tree-nuts, milk."),
            "max_price": {"type": "number", "description": "Maximum unit price in AUD."},
            "in_stock_only": {"type": "boolean", "description": "When true (default), hide out-of-stock items."},
            "brand": {"type": "string", "description": "Optional brand filter."},
            "limit": {"type": "integer", "description": "Maximum number of products to return. Default 8."},
        },
        ["query"],
    ),
    _function_tool(
        "add_to_cart",
        "Add a catalogue product to the signed-in customer's cart. "
        "Search first so the product id comes from the catalogue.",
        {
            "product_id": {"type": "string", "description": "Catalogue id, e.g. HB-1001."},
            "quantity": {"type": "integer", "description": "How many to add. Default 1."},
        },
        ["product_id"],
    ),
    _function_tool(
        "view_cart",
        "Show the signed-in customer's current cart, including the delivery fee the backend calculated.",
        {},
        [],
    ),
    _function_tool(
        "check_order",
        "Look up the signed-in customer's orders. Pass order_id for one order, "
        "or omit it to list their recent orders. Cannot read another customer's order.",
        {
            "order_id": {
                "type": "string",
                "description": "One order id, such as ORD-5002. Omit it to list this customer's orders.",
            },
        },
        [],
    ),
    _function_tool(
        "report_issue",
        "Log a missing item, damaged item, or refund request for the signed-in customer. "
        "Call this when the customer says an item was missing or arrived damaged. "
        "Reading the order or the policy does not log the issue, and this does not "
        "itself issue a refund.",
        {
            "description": {"type": "string", "description": "What went wrong, in the customer's words."},
            "order_id": {"type": "string", "description": "Optional order id the issue refers to."},
            "issue_type": {
                "type": "string",
                "enum": sorted(_ISSUE_TYPES),
                "description": "Kind of issue. Default other.",
            },
            "product_ids": _string_array("Optional catalogue ids involved."),
        },
        ["description"],
    ),
    _function_tool(
        "retrieve_knowledge",
        "Retrieve store policy sections or product blurbs for a semantic question "
        "(delivery fees, returns, substitutions). Do not use this for filtered catalogue search.",
        {
            "query": {"type": "string", "description": "Natural-language question."},
            "top_k": {"type": "integer", "description": "How many passages to return. Default 5."},
            "source": {
                "type": "string",
                "enum": ["policy", "catalogue"],
                "description": "Optional corpus filter.",
            },
        },
        ["query"],
    ),
]


class ToolNotImplementedError(NotImplementedError):
    """Kept so older callers can still catch a missing tool implementation."""


def _retriever_for(service: ShoppingService) -> InMemoryRetriever:
    key = id(service)
    cached = _retrievers.get(key)
    if cached is None:
        cached = InMemoryRetriever(build_embedder(), service).build()
        _retrievers[key] = cached
    return cached


def clear_retriever_cache() -> None:
    """Drop cached indexes. Tests use this so embedder changes are visible."""
    _retrievers.clear()


def _string_list(value: Any) -> list[str] | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item).strip()]
    return [str(value)]


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def _clean_order_id(value: Any) -> str | None:
    """Treat a missing id, and the literal None some models send, as 'list orders'."""
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "none", "null"}:
        return None
    return text


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _dump(payload: Any) -> str:
    return json.dumps(payload, default=str)


def _search(service: ShoppingService, arguments: dict[str, Any]) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if arguments.get("category"):
        kwargs["category"] = str(arguments["category"])
    if arguments.get("subcategory"):
        kwargs["subcategory"] = str(arguments["subcategory"])
    dietary = _string_list(arguments.get("dietary_tags"))
    if dietary:
        kwargs["dietary_tags"] = dietary
    allergen_free = _string_list(arguments.get("allergen_free"))
    if allergen_free:
        kwargs["allergen_free"] = allergen_free
    max_price = _optional_float(arguments.get("max_price"))
    if max_price is not None:
        kwargs["max_price"] = max_price
    if "in_stock_only" in arguments and arguments["in_stock_only"] is not None:
        kwargs["in_stock_only"] = bool(arguments["in_stock_only"])
    if arguments.get("brand"):
        kwargs["brand"] = str(arguments["brand"])
    limit = _optional_int(arguments.get("limit"))
    if limit is not None:
        kwargs["limit"] = limit
    query = arguments.get("query")
    return service.search_products(None if query in {None, ""} else str(query), **kwargs)


def _report_issue(service: ShoppingService, customer_id: str, arguments: dict[str, Any]) -> dict[str, Any]:
    description = str(arguments.get("description") or "").strip()
    if not description:
        return {"ok": False, "error": "validation_error", "message": "description is required."}
    issue_type = str(arguments.get("issue_type") or "other")
    if issue_type not in _ISSUE_TYPES:
        return {
            "ok": False,
            "error": "validation_error",
            "message": f"issue_type must be one of: {', '.join(sorted(_ISSUE_TYPES))}.",
        }
    product_ids = _string_list(arguments.get("product_ids"))
    order_id = arguments.get("order_id")
    return service.report_issue(
        customer_id,
        description,
        order_id=str(order_id) if order_id else None,
        issue_type=issue_type,  # validated against IssueType above
        product_ids=product_ids,
    )


def _retrieve(service: ShoppingService, arguments: dict[str, Any]) -> dict[str, Any]:
    query = str(arguments.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "validation_error", "message": "query is required."}
    top_k = _optional_int(arguments.get("top_k")) or 5
    top_k = max(1, min(top_k, 10))
    source = arguments.get("source") or None
    if source not in {None, "policy", "catalogue"}:
        return {"ok": False, "error": "validation_error", "message": "source must be policy or catalogue."}
    hits = _retriever_for(service).retrieve(query, top_k=top_k, source=source)
    return {
        "ok": True,
        "count": len(hits),
        "hits": [
            {
                "id": hit.chunk.id,
                "source": hit.chunk.source,
                "score": round(hit.score, 4),
                "text": hit.chunk.text,
                "metadata": hit.chunk.metadata,
            }
            for hit in hits
        ],
    }


def execute_tool(name: str, arguments: dict[str, Any], *, service: ShoppingService, customer_id: str) -> str:
    """Run one tool and return a JSON string for the model."""
    if not isinstance(arguments, dict):
        return _dump({"ok": False, "error": "validation_error", "message": "tool arguments must be an object."})
    # The signed-in customer comes from the caller. Model-supplied ids are ignored.
    arguments = {key: value for key, value in arguments.items() if key not in {"customer_id", "customerId"}}
    try:
        if name == "search_products":
            payload = _search(service, arguments)
        elif name == "add_to_cart":
            product_id = str(arguments.get("product_id") or "").strip()
            if not product_id:
                payload = {"ok": False, "error": "validation_error", "message": "product_id is required."}
            else:
                quantity = _optional_int(arguments.get("quantity")) or 1
                payload = service.add_to_cart(customer_id, product_id, quantity)
        elif name == "view_cart":
            payload = service.view_cart(customer_id)
        elif name == "check_order":
            order_id = _clean_order_id(arguments.get("order_id"))
            if order_id:
                payload = service.get_order(order_id, customer_id=customer_id)
            else:
                payload = service.list_orders(customer_id)
        elif name == "report_issue":
            payload = _report_issue(service, customer_id, arguments)
        elif name == "retrieve_knowledge":
            payload = _retrieve(service, arguments)
        else:
            payload = {"ok": False, "error": "unknown_tool", "message": f"Unknown tool {name!r}."}
        return _dump(payload)
    except Exception as exc:  # noqa: BLE001 - tool boundary must return JSON, not raise
        return _dump(error_payload(exc))
