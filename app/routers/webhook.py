from fastapi import APIRouter, Request, HTTPException
from pydantic import BaseModel
import logging

router = APIRouter(prefix="/api/webhook", tags=["Webhook"])
logger = logging.getLogger("oro")

class DynamicVariablesResponse(BaseModel):
    system_status: str
    active_promotions: str
    delivery_queue: str
    market_context: str

@router.post("/telnyx", response_model=DynamicVariablesResponse)
async def telnyx_dynamic_variables(request: Request):
    """
    Telnyx AI Assistant Webhook.
    Called when a new voice call starts. Returns the live e-commerce context
    so the assistant has up-to-date knowledge during the conversation.
    """
    logger.info("Received Webhook from Telnyx AI Assistant Builder")
    
    # In a real production system, these would be fetched from a database
    # or an external API like Shopify/WooCommerce.
    # For now, we mock the live context.
    
    live_context = {
        "system_status": "All systems operational. Customer support is online.",
        "active_promotions": "We currently have a 10% discount on all electronics. Use code NAIJA10. Free delivery for orders above 50,000 Naira.",
        "delivery_queue": "Our dispatch riders are experiencing heavy traffic in Lagos today. Expected delivery time for Lagos is 2-3 days. Outside Lagos is 3-5 days.",
        "market_context": (
            "You are speaking to Nigerian customers. If they use Pidgin English (like 'how far', 'abeg', 'wahala'), "
            "respond politely and professionally but acknowledge you understand them. "
            "Never sound robotic. Keep answers under 2 sentences."
        )
    }
    
    return live_context
