"""UI Gateway: prompt intake, the draft/feedback cycle, decisions and the structured form."""

from .conversation import IConversation, NullConversation, RemoteConversation
from .gateway import UIGateway

__all__ = ["IConversation", "NullConversation", "RemoteConversation", "UIGateway"]
